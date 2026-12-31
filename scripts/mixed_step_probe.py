"""How long do real vLLM steps take that carry one prefill chunk beside a few decodes?  Builds a trace for it, then
sets the step log of a real run of that trace against augur's prices.

    python scripts/mixed_step_probe.py gen OUT.jsonl [--seed 0]
    MAXLEN=8192 scripts/real_trace_run.sh mixed_probe OUT.jsonl
    python scripts/mixed_step_probe.py table out/real/mixed_probe/steps.<pid>.jsonl [--csv F]

``gen``: blocks of ``n`` long-running decodes with ``kv`` prompt tokens each; while they run, prompts of every length in
CHUNKS arrive one at a time, REPS times in random order, and end with their first token. The lengths include multiples of
16 and their odd neighbours, because a matrix multiply may cost more at a token count that is not a multiple of 8.
``table``: median measured time, augur's price and the gap, per (chunk, decodes, KV per decode). Steps are grouped by what
the log says ran, so a prompt that met a different batch than planned is still counted correctly.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict

CHUNKS = (128, 256, 511, 512, 513, 768, 1000, 1023, 1024, 1025, 1032, 1040, 1536, 1537, 1900)
BLOCKS = [(0, 0)] + [(n, kv) for n in (1, 2, 4, 8, 16) for kv in (500, 2500)]
REPS = 6
GAP_S = 0.26  # longer than the longest probe step here plus a decode step, so probes do not meet


def gen(out: str, seed: int) -> None:
    """Write the trace. Called by: main."""
    rng, t, rows = random.Random(seed), 2.0, []
    for n, kv in BLOCKS:
        probes = [c for c in CHUNKS for _ in range(REPS)]
        rng.shuffle(probes)
        warm = 1.0 + 0.4 * n * kv / 2500
        lasts = warm + len(probes) * (GAP_S + 0.01) + 1.0
        for i in range(n):  # more output than they can produce: the client drops them when the block's probes are through
            rows.append((t + 0.02 * i, kv + i, 4000, lasts))
        t += warm
        for c in probes:
            rows.append((t, c, 1, None))
            t += GAP_S + rng.random() * 0.02
        t += 3.0
    with open(out, "w") as f:
        for at, n_in, n_out, lasts in sorted(rows, key=lambda r: r[0]):
            row = {"input_toks": n_in, "output_toks": n_out, "arrival_time_ns": int(at * 1e9)}
            if lasts:
                row["cancel_after_ns"] = int(lasts * 1e9)
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} requests, {t:.0f} s of arrivals")


def table(log: str, csv_path: str | None, model: str, hardware: str) -> None:
    """Print the medians. Called by: main."""
    from augur.cost.profiles import default_fork
    from augur.verify.replay import read_log
    from augur.verify.stepcheck import make_pricer, price_steps

    cost, disp = make_pricer(model, hardware, default_fork(), 128, 2048, 8192)
    groups = defaultdict(list)
    for p in price_steps(read_log(log), cost, disp):
        dec = [s for s in p.shape.seqs if s.is_decode]
        pre = [s for s in p.shape.seqs if not s.is_decode]
        if len(pre) > 1:
            continue
        kv = round(statistics.mean(s.num_computed_before for s in dec) / 1000) if dec else 0
        groups[pre[0].num_new if pre else 0, len(dec), kv].append((p.measured_ns / 1e6, p.predicted_ns / 1e6))
    rows = [(c, n, kv, len(v), statistics.median(m for m, _ in v), statistics.median(q for _, q in v))
            for (c, n, kv), v in sorted(groups.items()) if len(v) >= 3]
    print(f"{'chunk':>6}{'decodes':>8}{'KV k':>5}{'steps':>6}{'real ms':>9}{'price ms':>9}{'gap ms':>8}")
    for c, n, kv, k, m, q in rows:
        print(f"{c:>6}{n:>8}{kv:>5}{k:>6}{m:>9.2f}{q:>9.2f}{m - q:>8.2f}")
    if csv_path:
        with open(csv_path, "w") as f:
            f.write("chunk,decodes,kv_k,steps,real_ms,price_ms\n")
            f.writelines(f"{c},{n},{kv},{k},{m:.3f},{q:.3f}\n" for c, n, kv, k, m, q in rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("out")
    g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("table")
    t.add_argument("log")
    t.add_argument("--csv", default=None)
    t.add_argument("--model", default="Qwen/Qwen3-1.7B")
    t.add_argument("--hardware", default="RTX4060Ti")
    a = p.parse_args()
    gen(a.out, a.seed) if a.cmd == "gen" else table(a.log, a.csv, a.model, a.hardware)


if __name__ == "__main__":
    main()
