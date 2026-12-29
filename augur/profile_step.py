"""Whole decode steps on a real server, against the sum of the profiled layers.

The profiler times one layer at a time; a server runs a decode step as one CUDA graph, a little faster (RTX 4060 Ti,
Qwen3-1.7B: nothing at one request, 0.2-0.9 ms of 14-41 ms at 128). This makes a workload of equal batches, reads the
step log of its run and stores the difference in the profile, as ``decode_step`` (``augur.cost.tables``):

    python -m augur.profile_step workload batches.jsonl [--max-num-seqs 128] [--kv-tokens 80000]
    AUGUR_STEP_LOG=log vllm serve MODEL --async-scheduling --scheduler-cls augur.verify.hooks.LoggingAsyncScheduler ...
    python -m augur.verify.client ... batches.jsonl            (or both: ASYNC=1 scripts/real_trace_run.sh NAME batches.jsonl)
    python -m augur.profile_step fit log.PID.jsonl --profile augur/profiles/<hw>/<model>/bf16-tp1.json.gz

The batches are made up and carry no traffic pattern: requests of one length arrive together, answer 100 tokens and are
gone before the next batch. Async scheduling, so that a step lasts as long as the GPU works on it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
from pathlib import Path
from types import SimpleNamespace

from augur.profile_decode import padded

COUNTS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128)
SIZES, ANSWER = (32, 400, 1000), 100
ALONE = (4096, 8000, 20000)  # longer contexts, one request only


def batches(max_num_seqs: int, kv_tokens: int, seed: int = 99, max_len: int = 8192) -> list[dict]:
    """The workload's requests. Called by: main."""
    rng, t, rows = random.Random(seed), 1.0, []
    for size in (*SIZES, *(size for size in ALONE if size + ANSWER <= max_len)):
        for n in (n for n in (COUNTS if size in SIZES else COUNTS[:1]) if n <= max_num_seqs and n * (size + ANSWER) <= kv_tokens):
            rows += [{"input_toks": size, "output_toks": ANSWER, "arrival_time_ns": int(t * 1e9),
                      "input_tok_ids": [rng.randrange(1000, 150_000) for _ in range(size)]} for _ in range(n)]
            t += 3.0 + n * (0.04 + size / 9000)
    return rows


class CaptureSizes:
    """vLLM's CUDA-graph dispatcher as far as decode-only steps need it: the padded size. Called by: main."""

    @staticmethod
    def dispatch(num_tokens, uniform_decode=False):
        return "graph", SimpleNamespace(num_tokens=padded(num_tokens))


def fit(steps: list[tuple[int, float, int, int]]) -> dict:
    """``decode_step`` from (requests, mean KV length, measured ns, priced ns) of decode-only steps: for every length the
    median of measured less priced per count, at most zero (a real step is not slower than its layers); beyond ``SIZES`` for one request only. Called by: main."""
    out = {"kv": [], "counts": [], "ns": []}
    for size in SIZES:
        mine = [s for s in steps if size <= s[1] <= size + ANSWER + 1]
        by = {n: [m - p for k, _, m, p in mine if k == n] for n in sorted({s[0] for s in mine})}
        by = {n: v for n, v in by.items() if n in COUNTS and len(v) >= ANSWER // 2}
        if by:
            out["kv"].append(size + ANSWER // 2)
            out["counts"].append(list(by))
            out["ns"].append([min(0, round(statistics.median(v))) for v in by.values()])
    for size in ALONE if out["kv"] else ():  # the other batch sizes keep their value of the longest context they were measured at
        mine = [m - p for n, kv, m, p in steps if n == 1 and size <= kv <= size + ANSWER + 1]
        if len(mine) >= ANSWER // 2:
            last = {**dict(zip(out["counts"][-1], out["ns"][-1])), 1: min(0, round(statistics.median(mine)))}
            out["kv"].append(size + ANSWER // 2)
            out["counts"].append(sorted(last))
            out["ns"].append([last[n] for n in sorted(last)])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["workload", "fit"])
    p.add_argument("path", type=Path, help="workload: the file to write; fit: the step log of its run")
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--kv-tokens", type=int, default=80_000, help="KV cache of the server, less some room")
    p.add_argument("--max-model-len", type=int, default=8192, help="the server's (20,100 and more: contexts to 20,000 tokens)")
    p.add_argument("--profile", type=Path)
    a = p.parse_args()
    if a.what == "workload":
        a.path.write_text("".join(json.dumps(r) + "\n" for r in batches(a.max_num_seqs, a.kv_tokens, max_len=a.max_model_len)))
        return
    if not a.profile:
        p.error("fit needs --profile")
    from augur.cost.tables import TableCost
    from augur.verify.replay import is_async, read_log
    from augur.verify.stepcheck import price_steps
    events = read_log(str(a.path))
    if not is_async(events):
        p.error("the run must use async scheduling")
    prof = json.loads(gzip.decompress(a.profile.read_bytes()))
    prof.pop("decode_step", None)
    a.profile.write_bytes(gzip.compress(json.dumps(prof, separators=(",", ":")).encode(), 9, mtime=0))
    priced = price_steps(events, TableCost(a.profile), CaptureSizes())
    steps = [(len(s.shape.seqs), statistics.mean(q.num_computed_before for q in s.shape.seqs), s.measured_ns, s.predicted_ns)
             for s in priced if s.shape.seqs and all(q.is_decode for q in s.shape.seqs)]
    prof["decode_step"] = fit(steps)
    prof.setdefault("provenance", {})["decode_step"] = {
        "what": "whole decode steps of equal, made-up batches on vllm serve (async scheduling) less the sum of the layer "
                "tables, median per batch size and context length (augur.profile_step)", "steps": len(steps)}
    a.profile.write_bytes(gzip.compress(json.dumps(prof, separators=(",", ":")).encode(), 9, mtime=0))
    print(json.dumps(prof["decode_step"]))


if __name__ == "__main__":
    main()
