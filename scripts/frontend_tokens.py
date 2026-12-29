"""Front-end times for token-id prompts, from a run of augur.verify.client against a real server (scripts/real_trace_run.sh).

usage: python scripts/frontend_tokens.py workload OUT.jsonl [LENGTH ...]   120 single requests of these many made-up tokens in turn (default 256 1024 4096),
                                                                          SPACING_S seconds apart (environment, default 1)
       python scripts/frontend_tokens.py fit RUNDIR             client send -> engine arrival, and engine's first token -> client, per prompt length, with the line through the first
Only requests that find the engine idle count: the others also wait for the running step. Both sides use the machine's monotonic clock (client.json's clock_start_ns, the step log's t)."""

import csv
import glob
import json
import os
import random
import sys

import numpy as np

from augur.trace.workload import call_id
from augur.verify.replay import read_log


def workload(path, *lengths):
    lengths = [int(n) for n in lengths] or [256, 1024, 4096]
    gap = float(os.environ.get("SPACING_S", 1))
    rng = random.Random(5)
    with open(path, "w") as f:
        for i in range(120):
            n = lengths[i % len(lengths)]
            f.write(json.dumps({"input_toks": n, "output_toks": 32, "arrival_time_ns": int((1 + i * gap) * 1e9),
                                "input_tok_ids": [rng.randrange(1000, 150_000) for _ in range(n)]}) + "\n")


def fit(run):
    events = read_log(glob.glob(f"{run}/steps.*.jsonl")[0])
    start = json.load(open(f"{run}/client.json"))["clock_start_ns"]
    added = {call_id(e["rid"]): e["t"] for e in events if e["ev"] == "add"}
    first = {}
    for e in events:
        if e["ev"] == "upd":
            for rid in e["out"]:
                first.setdefault(call_id(rid), e["t"])
    ends = {call_id(rid): e["t"] for e in events if e["ev"] == "upd" for rid in e["fin"]}
    rows, total = [], 0
    for r in csv.DictReader(open(f"{run}/client.csv")):
        sent, cid = start + int(r["arrival"]), f"req_{r['request id']}"
        total += 1
        if any(added[c] < sent < ends.get(c, sent) for c in added if c != cid):
            continue
        rows.append((int(r["input"]), (added[cid] - sent) / 1e6, (sent + int(float(r["TTFT"])) - first[cid]) / 1e6))
    a = np.array(rows)
    print(f"{len(a)} of {total} requests found the engine idle")
    for n in np.unique(a[:, 0]):
        q = a[a[:, 0] == n]
        print(f"{n:6.0f} tokens, {len(q)} requests: intake median {np.median(q[:, 1]):.2f} (p10 {np.percentile(q[:, 1], 10):.2f}, p90 {np.percentile(q[:, 1], 90):.2f}) ms;"
              f" first token to the client median {np.median(q[:, 2]):.2f} (p10 {np.percentile(q[:, 2], 10):.2f}, p90 {np.percentile(q[:, 2], 90):.2f}) ms")
    b, c = np.polyfit(a[:, 0], a[:, 1], 1)
    print(f"intake: {c:.2f} ms + {b * 1e3:.2f} us a token")


if __name__ == "__main__":
    {"workload": workload, "fit": fit}[sys.argv[1]](*sys.argv[2:])
