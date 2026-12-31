"""Measure --tp-link-bw and --tp-link-latency-ns for this host: NCCL's all-reduce, which a tensor-parallel engine runs twice
a layer, at the sizes it has (hidden size x 2 bytes per token), over the visible GPUs.

    CUDA_VISIBLE_DEVICES=0,1 python scripts/tp_link_bench.py [--bytes-per-token 4096] [--out F.json]

augur prices an all-reduce of B bytes over N GPUs as a ring: 2 (N-1) hops of latency + B / N / bandwidth. The two numbers are
the least-squares fit of that to the medians, each weighted by 1 / time so that small steps count as much as large ones.
Bandwidth is in GiB/s, as ASTRA-Sim and --tp-link-bw take it."""

from __future__ import annotations

import argparse
import json
import statistics

TOKENS = (1, 4, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048)


def rank_main(rank: int, n: int, bytes_per_token: int, out) -> None:
    """One GPU's part. Called by: main (one process per GPU)."""
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29533", world_size=n, rank=rank)
    rows = []
    for tokens in TOKENS:
        x = torch.zeros(tokens * bytes_per_token // 2, dtype=torch.bfloat16, device="cuda")
        times = []
        for i in range(60):  # back to back on the GPU, timed by its own clock, as in a forward pass
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(8):
                dist.all_reduce(x)
            b.record()
            b.synchronize()
            if i >= 10:
                times.append(a.elapsed_time(b) * 1e6 / 8)
        rows.append((tokens, tokens * bytes_per_token, statistics.median(times)))
    if rank == 0:
        out.put(rows)
    dist.barrier()
    dist.destroy_process_group()


def fit(rows, n: int) -> tuple[float, float]:
    """(GiB/s, latency ns) of the ring formula. Called by: main."""
    hops = 2 * (n - 1)
    pts = [(size / n, t / hops, 1 / t ** 2) for _, size, t in rows]  # hop time = latency + chunk / bandwidth
    w, wx, wy = sum(p[2] for p in pts), sum(p[2] * p[0] for p in pts), sum(p[2] * p[1] for p in pts)
    wxx, wxy = sum(p[2] * p[0] ** 2 for p in pts), sum(p[2] * p[0] * p[1] for p in pts)
    slope = (w * wxy - wx * wy) / (w * wxx - wx ** 2)  # ns per byte
    return 1e9 / slope / (1 << 30), (wy - slope * wx) / w


def main() -> None:
    import torch
    import torch.multiprocessing as mp
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bytes-per-token", type=int, default=4096, help="hidden size x 2 (Qwen3-1.7B: 4096)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    n = torch.cuda.device_count()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=rank_main, args=(r, n, a.bytes_per_token, q)) for r in range(n)]
    for x in procs:
        x.start()
    rows = q.get(timeout=300)
    for x in procs:
        x.join()
    bw, lat = fit(rows, n)
    for tokens, size, t in rows:
        model = 2 * (n - 1) * (lat + size / n / (bw * (1 << 30) / 1e9))
        print(f"{tokens:>6} tokens {size:>9} bytes {t / 1e3:9.1f} us  fit {model / 1e3:9.1f} us")
    print(f"--tp-link-bw {bw:.2f} --tp-link-latency-ns {lat:.0f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"gpus": n, "rows": rows, "tp_link_bw": bw, "tp_link_latency_ns": lat}, f)


if __name__ == "__main__":
    main()
