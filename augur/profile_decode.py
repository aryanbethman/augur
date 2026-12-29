"""Decode-only attention the way vLLM runs it: the batch padded to a CUDA-graph size, and requests of unequal context.

The profiler's attention table is timed on batches as they are, all requests equally long, and its skew sweep on
batches of 2, 4, 8, 16, ... requests of two lengths. Agent workloads run 2 to 16 requests of very different, long
contexts; there the kernel's time depends on both (RTX 4060 Ti, Qwen3-1.7B, 360 batches of real runs: 6% mean error,
15% at 5 requests). This module times them:

    python -m augur.profile_decode measure --out decode.json [--max-kv 24574] [--max-num-seqs 128]        (GPU 0)
    python -m augur.profile_decode fit decode.json --profile augur/profiles/<hw>/<model>/bf16-tp1.json.gz

``grid``  every count to 17, every 4 to 64, every 8 above, at the KV lengths of the profile and half way between
``mix``   random batches: the total is log-uniform, the shares log-normal with a random spread

``fit`` writes the profile's ``decode_attention`` entry: the grid, and for every count two weights that turn the time of
an even batch into that of an uneven one (``augur.cost.tables``), by relative least squares on the random batches. The
grid is shifted by what the profile's own table has on top of the bare kernel call, one number per count. Calls
shorter than ``LAUNCH_NS`` are not used: there the CPU's launches are timed, not the GPU; the profile's table stays,
but for one request, whose times are those of ``alone``.

``alone`` one request, whose calls are short and whose KV may fit the GPU's L2: timed back to back behind other work, each call on
          other blocks, as a server's layers (repeating one cache reads 119 us at 8,192 tokens on an RTX 4060 Ti, layers in turn 148)

One kernel call is timed as in ``augur.profile_shared``: four caches in turn, blocks scattered over the cache.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import statistics
from pathlib import Path

BLOCK, ROTATE, LAYERS = 16, 4, 28
LAUNCH_NS = 200_000  # a call launched back to back takes some 0.1 ms even when the kernel needs less (i7-12700)
CAPTURE = [1, 2, 4, *range(8, 257, 8), *range(272, 1025, 16)]  # vLLM's default graph sizes


def padded(n: int) -> int:
    """Requests the kernel sees when ``n`` are decoding."""
    return next((c for c in CAPTURE if c >= n), n)


def counts(max_num_seqs: int) -> list[int]:
    return [n for n in (*range(1, 18), *range(20, 65, 4), *range(72, max_num_seqs + 1, 8)) if n <= max_num_seqs]


def kv_lengths(max_kv: int) -> list[int]:
    powers = [2 ** i for i in range(4, 20) if 2 ** i < max_kv]
    return sorted({*powers, *(p * 3 // 2 for p in powers if 256 <= p and p * 3 // 2 < max_kv), max_kv})


def mixes(max_num_seqs: int, max_kv: int, max_total: int, per_count: int = 60, seed: int = 1) -> list[list[int]]:
    """Random KV lengths, ``per_count`` batches for every count of ``counts`` above one."""
    rng, out = random.Random(seed), []
    for n in counts(max_num_seqs):
        for _ in range(per_count if n > 1 else 0):
            total = math.exp(rng.uniform(math.log(max(2000, 64 * n)), math.log(min(max_total, n * max_kv))))
            spread = rng.uniform(0.1, 1.5)
            w = [rng.lognormvariate(0, spread) for _ in range(n)]
            out.append([min(max_kv, max(BLOCK, int(total * x / sum(w)))) for x in w])
    return [m for m in out if sum(-(-k // BLOCK) for k in m) * BLOCK <= max_total]


def measure(out: Path, max_kv: int, max_num_seqs: int, max_total: int | None, heads: tuple[int, int, int]) -> None:
    import torch
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    hq, hkv, dim = heads
    if max_total is None:
        max_total = min(32 * max_kv, int(0.6 * torch.cuda.mem_get_info(0)[0] / (ROTATE * 4 * hkv * dim)))  # K and V, 2 bytes each
    dev, nblocks = "cuda:0", 1 + max_total // BLOCK
    torch.manual_seed(0)
    caches = [tuple(torch.randn(nblocks, BLOCK, hkv, dim, device=dev, dtype=torch.bfloat16) for _ in range(2))
              for _ in range(ROTATE)]

    def shot(kv: list[int], reps: int = 6) -> float:
        n, rows, blocks = len(kv), padded(len(kv)), [-(-k // BLOCK) for k in kv]
        table, free, at = torch.zeros(rows, max(blocks), dtype=torch.int32), torch.randperm(nblocks - 1, dtype=torch.int32) + 1, 0
        for i, b in enumerate(blocks):
            table[i, :b] = free[at:at + b]
            at += b
        table = table.to(dev)
        q = torch.randn(rows, hq, dim, device=dev, dtype=torch.bfloat16)
        cu = torch.arange(rows + 1, dtype=torch.int32, device=dev).clamp(max=n)
        used = torch.zeros(rows, dtype=torch.int32, device=dev)
        used[:n] = torch.tensor(kv, dtype=torch.int32)

        def sweep():
            for k, v in caches:
                flash_attn_varlen_func(q, k, v, 1, cu, max(kv) + 1, seqused_k=used, block_table=table, causal=True,
                                       out=torch.empty_like(q), fa_version=2)
        for _ in range(2):
            sweep()
        times = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            sweep()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1e6 / ROTATE)
        return round(statistics.median(times))

    busy = torch.randn(9000, 9000, device=dev)

    def alone(kv: int, reps: int = 5) -> float:
        per, q = -(-kv // BLOCK), torch.randn(1, hq, dim, device=dev, dtype=torch.bfloat16)
        cu, used = torch.arange(2, dtype=torch.int32, device=dev), torch.tensor([kv], dtype=torch.int32, device=dev)
        turns = min(LAYERS, (nblocks - 1) // per * ROTATE)
        free = torch.randperm(nblocks - 1, dtype=torch.int32) + 1
        tables = [free[i // ROTATE * per:(i // ROTATE + 1) * per].view(1, per).to(dev) for i in range(turns)]
        times = []
        for _ in range(reps + 1):
            torch.cuda.synchronize()
            busy @ busy  # keeps the GPU at work while the calls below are launched
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for i in range(LAYERS):
                k, v = caches[i % turns % ROTATE]
                flash_attn_varlen_func(q, k, v, 1, cu, kv + 1, seqused_k=used, block_table=tables[i % turns], causal=True,
                                       out=torch.empty_like(q), fa_version=2)
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1e6 / LAYERS)
        return round(statistics.median(times[1:]))

    grid = [[n, kv, shot([kv] * n)] for n in counts(max_num_seqs) for kv in kv_lengths(max_kv)
            if n * -(-kv // BLOCK) * BLOCK <= max_total]
    mix = [[m, shot(m)] for m in mixes(max_num_seqs, max_kv, max_total)]
    out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "heads": list(heads), "grid": grid, "mix": mix,
                               "alone": [[kv, alone(kv)] for kv in kv_lengths(max_kv)]}))


def fit(data: dict, profile: dict) -> dict:
    """The ``decode_attention`` entry of ``profile`` from ``measure``'s output. Called by: main."""
    import numpy as np
    from augur.cost.tables import _Attention, _interp1d

    (by_q,) = profile["attention"].values()
    table, grid = _Attention(by_q["1"]), {}
    for n, kv, ns in data["grid"]:
        grid.setdefault(n, ([], []))
        grid[n][0].append(kv)
        grid[n][1].append(ns)
    # Where the batch is not padded, the profiler timed the same thing through vLLM's attention layer.
    same, extra = [], []
    for n in grid:
        gaps = [table.lookup(0, 0, n, kv) - ns for kv, ns in zip(*grid[n]) if ns >= LAUNCH_NS and kv <= table.limits["decode KV length"]]
        if gaps and padded(n) == n and n in table.nd_of[0]:
            same.append(n)
            extra.append(statistics.median(gaps))
    weights = []
    for n in grid:
        rows = []
        for m, ns in data["mix"]:
            if len(m) == n and n > 1 and ns >= LAUNCH_NS:
                mean, top = sum(m) / n, sum(sorted(m)[n // 2:])
                e, x = _interp1d(*grid[n], mean), _interp1d(*grid[n], max(m))
                rows.append(((x - e) / ns, (top - (n + 1) // 2 * mean) / (n * mean) * e / ns, 1 - e / ns))
        r = np.array(rows)
        weights.append([round(float(w), 4) for w in np.linalg.lstsq(r[:, :2], r[:, 2], rcond=None)[0]] if len(r) > 7 else [0.0, 0.0])
    shift = {n: int(np.interp(n, same, extra)) for n in grid}
    values = {n: [round(ns + shift[n] if ns >= LAUNCH_NS else table.lookup(0, 0, n, kv)) for kv, ns in zip(*grid[n])] for n in grid}
    ns = [[grid[n][0], values[n]] for n in grid]
    if 1 in grid and data.get("alone"):  # shots of before 2026-12-29 lack it
        ns[list(grid).index(1)] = [list(column) for column in zip(*data["alone"])]
    return {"counts": list(grid), "ns": ns, "uneven": weights}


def store(profile_path: Path, entry: dict, data: dict) -> None:
    """Write the entry and how it was measured into the profile. Called by: main."""
    p = json.loads(gzip.decompress(profile_path.read_bytes()))
    p["decode_attention"] = entry
    p.setdefault("provenance", {})["decode_attention"] = {
        "gpu": data["gpu"], "heads": data["heads"], "grid_shots": len(data["grid"]), "uneven_batches": len(data["mix"]),
        "what": "flash-attn v2 on decode batches padded to vLLM's CUDA-graph sizes; uneven batches are synthetic (augur.profile_decode)"}
    profile_path.write_bytes(gzip.compress(json.dumps(p, separators=(",", ":")).encode(), 9, mtime=0))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["measure", "fit"])
    p.add_argument("data", type=Path, nargs="?", help="fit: measure's output")
    p.add_argument("--profile", type=Path, help="fit: the profile to add the entry to")
    p.add_argument("--out", type=Path)
    p.add_argument("--max-kv", type=int, default=24574)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--max-total", type=int, default=None,
                   help="most KV tokens in a batch (default: what 60%% of the free GPU memory holds four times, at most 32 x --max-kv)")
    p.add_argument("--q-heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    a = p.parse_args()
    if a.what == "fit":
        if not (a.data and a.profile):
            p.error("fit needs measure's output and --profile")
        data = json.loads(gzip.decompress(a.data.read_bytes()) if a.data.suffix == ".gz" else a.data.read_text())
        store(a.profile, fit(data, json.loads(gzip.decompress(a.profile.read_bytes()))), data)
        return
    if not a.out:
        p.error("measure needs --out")
    measure(a.out, a.max_kv, a.max_num_seqs, a.max_total, (a.q_heads, a.kv_heads, a.head_dim))


if __name__ == "__main__":
    main()
