"""Measure the host CPU cost of vLLM's structured-output work, for augur/sim/grammar.py.

Runs `augur` in this process with timers on vLLM's StructuredOutputManager: the backend's start-up, every grammar
compile (first time or repeat; xgrammar's compiler caches), and each step's bitmask fill and FSM advance per request.
Give it the arguments of an `augur` run, with --replay-tokens of a real run so the grammars see the real tokens:

    python scripts/grammar_costs.py --model Qwen/Qwen3-1.7B --structured-outputs --workload w.jsonl \\
        --replay-tokens real/tokens.jsonl --num-gpu-blocks 4000 --hardware RTX4060Ti --quiet
"""

import contextlib
import io
import json
import statistics
import sys
import time

from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

compiles, fills, accepts, init = [], [], [], []
seen: set = set()


def timed(fn, sink, tag=None):
    def wrapper(self, *a, **k):
        t = time.perf_counter()
        try:
            return fn(self, *a, **k)
        finally:
            sink.append((time.perf_counter() - t, *(tag(self, *a) if tag else ())))
    return wrapper


def compile_tag(self, request):
    kind, spec = request.structured_output_request.structured_output_key
    key = (kind, spec)
    hit = key in seen
    seen.add(key)
    return kind.name, len(spec), hit


StructuredOutputManager._create_grammar = timed(StructuredOutputManager._create_grammar, compiles, compile_tag)
StructuredOutputManager.grammar_bitmask = timed(StructuredOutputManager.grammar_bitmask, fills,
                                                lambda self, reqs, ids, spec: (len(ids),))
StructuredOutputManager.accept_tokens = timed(StructuredOutputManager.accept_tokens, accepts,
                                              lambda self, req, toks: (len(toks),))
XgrammarBackend.__post_init__ = timed(XgrammarBackend.__post_init__, init)


def main() -> None:
    from augur.cli import main as augur_main
    with contextlib.redirect_stdout(io.StringIO()):
        augur_main(sys.argv[1:])
    miss = [c for c in compiles if not c[3]]
    hit = [c for c in compiles if c[3]]
    n_fill = sum(n for _, n in fills)
    out = {
        "backend_init_ms": round(1e3 * sum(t for t, in init), 1),
        "compile_miss": {"n": len(miss), "mean_ms": round(1e3 * statistics.mean(c[0] for c in miss), 2),
                         "median_ms": round(1e3 * statistics.median(c[0] for c in miss), 2),
                         "by_kind_ms": {k: round(1e3 * statistics.mean(c[0] for c in miss if c[1] == k), 2)
                                        for k in sorted({c[1] for c in miss})}},
        "compile_hit": {"n": len(hit), "mean_ms": round(1e3 * statistics.mean(c[0] for c in hit), 3) if hit else None},
        "bitmask_fill": {"calls": len(fills), "requests": n_fill,
                         "us_per_request": round(1e6 * sum(t for t, _ in fills) / n_fill, 1)},
        "accept_tokens": {"calls": len(accepts), "us_per_call": round(1e6 * statistics.mean(t for t, _ in accepts), 1)},
        "step_us_per_request": round(1e6 * (sum(t for t, _ in fills) + sum(t for t, _ in accepts)) / n_fill, 1),
        "compile_ms_by_size": sorted((c[2], round(1e3 * c[0], 2), c[1]) for c in miss)[::max(1, len(miss) // 12)],
    }
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
