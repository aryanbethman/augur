"""Check augur against every recorded real vLLM run it can find: replay each step for step, then simulate it afresh and
compare the times with the client's.

usage: python scripts/check_real_runs.py --runs DIR [DIR ...] --traces DIR [DIR ...] --out DIR [--jobs 8] [--no-times]
           [--only REGEX] [--no-replay] [-- AUGUR ARGS]

A run is a directory holding steps*.jsonl (augur.verify.hooks), server*.log and client.csv, as scripts/real_trace_run.sh
writes it. Its engine settings come from vllm serve's "non-default args" line and its KV cache from "GPU KV cache size".
Its trace is found among the .jsonl files under --traces: the one with every logged prompt's length whose arrivals the log
follows most closely (several traces can hold the same requests at different rates). Two-engine runs (dense DP, two
servers) replay as two engines, DP of a MoE model as one lockstep group; those and TP runs are replayed only.
Prints a line per run and writes OUT/results.jsonl. Times of a run whose client held requests back, or whose GPU was
clocked down, are not augur's error: leave those out when averaging.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
KV_BLOCK = 16  # vLLM 0.33's, on which the runs so far were made


def read_trace(path: str):
    """(prompt length per call id, arrival per first call id, whether calls carry priorities), or None. Called by: main."""
    prompts, arrivals, priority = {}, {}, False
    try:
        with open(path) as f:
            for n, line in enumerate(f):
                d = json.loads(line)
                if "sub_requests" in d:
                    sid = str(d.get("session_id", f"session_{n}"))
                    arrivals[f"{sid}#0"] = int(d["arrival_time_ns"])
                    prompts.update((f"{sid}#{i}", int(s["input_toks"])) for i, s in enumerate(d["sub_requests"]))
                else:
                    prompts[f"req_{n}"], arrivals[f"req_{n}"] = int(d["input_toks"]), int(d["arrival_time_ns"])
                    priority |= bool(d.get("priority"))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None  # not a trace
    return (prompts, arrivals, priority) if prompts else None


def find_trace(traces: dict, adds: dict, priority: bool):
    """(mean arrival deviation in ms, path) of the trace a log came from, or None. ``adds``: call id -> (prompt, time).
    Called by: check."""
    best = None
    for path, (prompts, arrivals, has_priority) in traces.items():
        if has_priority != priority or any(prompts.get(c) != n for c, (n, _) in adds.items()):
            continue
        first = sorted((c for c in arrivals if c in adds), key=arrivals.get)
        if first:
            offset = adds[first[0]][1] - arrivals[first[0]]
            dev = sum(abs(adds[c][1] - arrivals[c] - offset) for c in first) / len(first) / 1e6
            best = min(best or (dev, path), (dev, path))
    return best


def server_flags(run: str) -> tuple[dict, list[str]]:
    """(vllm serve's non-default arguments, augur's flags for the same engine). Called by: check."""
    logs = [open(p, errors="replace").read() for p in sorted(glob.glob(f"{run}/server*.log"))]
    line = next(x for t in logs for x in t.splitlines() if "non-default args:" in x)
    # config objects print as Name(field=value): read them as dicts
    a = eval(re.sub(r"\b[A-Z]\w+\(", "dict(", line.split("non-default args:", 1)[1].strip()), {"__builtins__": {}, "dict": dict})
    kv = int(re.findall(r"GPU KV cache size: ([0-9,]+)", logs[0])[-1].replace(",", "")) // KV_BLOCK
    flags = ["--model", a["model"], "--hardware", "RTX4060Ti", "--block-size", str(KV_BLOCK),
             "--num-gpu-blocks", str(a.get("num_gpu_blocks_override") or kv), "--max-model-len", str(a["max_model_len"]),
             "--max-num-seqs", str(a["max_num_seqs"]), "--max-num-batched-tokens", str(a["max_num_batched_tokens"]),
             "--async-scheduling" if a.get("async_scheduling", True) else "--no-async-scheduling",
             "--no-recorded-outputs", "--filler-vocab", "150000", "--quiet"]
    if a.get("enable_prefix_caching") is False:
        flags.append("--no-prefix-caching")
    if a.get("scheduling_policy", "fcfs") != "fcfs":
        flags += ["--scheduling-policy", a["scheduling_policy"]]
    if spec := a.get("speculative_config"):
        flags += ["--num-speculative-tokens", str((json.loads(spec) if isinstance(spec, str) else spec)["num_speculative_tokens"])]
    if a.get("kv_offloading_size"):
        flags += ["--kv-offload-gib", str(a["kv_offloading_size"]), "--kv-offload-gbps", "12.7"]
        if extra := (a.get("kv_transfer_config") or {}).get("kv_connector_extra_config"):
            flags += ["--kv-offload-extra-config", json.dumps(extra)]
    if a.get("tensor_parallel_size", 1) > 1:
        flags += ["--tp", str(a["tensor_parallel_size"])]
    if policy := re.search(r"logged_sched\.Logging(\w+)", str(a.get("scheduler_cls"))):  # examples/ with the step log added
        flags += ["--scheduler-cls", f"examples.scheduler_policies.{policy[1]}"
                  + ("AsyncScheduler" if a.get("async_scheduling", True) else "Scheduler")]
    return a, flags


def given_up(path: str) -> list[tuple[int, int]]:
    """(ns waited, output tokens received) of the calls whose client gave up. Called by: check."""
    csv.field_size_limit(1 << 30)  # a row holds every token's latency
    with open(path, newline="") as f:
        return [(int(r["latency"]), int(r["output"])) for r in csv.DictReader(f) if r.get("cancelled") in ("1", "True")]


def check(run: str, traces: dict, out: str, times: bool, replay: bool, extra_args: list[str]) -> dict:
    """One run's replay and times. Called by: main."""
    from augur.trace.workload import call_id
    from augur.verify.compare import load
    from augur.verify.replay import compare, compare_runs
    name = "_".join(run.rstrip("/").split("/")[-4:])
    logs, res = sorted(glob.glob(f"{run}/steps*.jsonl")), {"run": run}
    try:
        a, flags = server_flags(run)
        adds = {}
        for path in logs:
            with open(path) as f:
                for e in map(json.loads, f):
                    if e["ev"] == "add":
                        adds.setdefault(call_id(e["rid"]), (e["prompt"], e["t"]))
        found = find_trace(traces, adds, a.get("scheduling_policy") == "priority")
        if not found:
            return {**res, "error": "no trace has its requests"}
        res["trace"] = found[1]
        flags += ["--workload", found[1]]
        with open(found[1]) as f:
            if "structured_outputs" in f.read():
                flags.append("--structured-outputs")
        if os.path.exists(f"{run}/tokens.jsonl"):
            flags += ["--replay-tokens", f"{run}/tokens.jsonl"]
        several, tp, log = len(logs) > 1, a.get("tensor_parallel_size", 1), logs[0]
        fixed = ["--cost", "fixed"] if tp > 1 else []  # a replay takes its times from the log
        if several:
            log = f"{run}/steps"
            if a.get("enable_expert_parallel"):
                fixed = ["--cost", "fixed", "--hbm-gb", "16", "--model-config", f"{a['model']}/config.json",
                         "--dp", str(a["data_parallel_size"]), "--enable-expert-parallel"]
            else:
                fixed = ["--engines", str(len(logs)), "--router", "round-robin"]

        def augur(*extra) -> None:
            env = dict(os.environ, PYTHONHASHSEED="0", VLLM_LOGGING_LEVEL="ERROR", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1")
            p = subprocess.run([sys.executable, "-W", "ignore", "-m", "augur.cli", *flags, *extra], cwd=ROOT, env=env,
                               capture_output=True, text=True)
            if p.returncode:
                raise RuntimeError(p.stderr.strip().splitlines()[-1])
        rep = os.path.join(out, name)
        if replay:
            augur(*fixed, "--replay-durations", log, "--step-log-vllm", rep)
            written = glob.glob(f"{glob.escape(rep)}.*jsonl")
            r = list(compare_runs(log, rep).values()) if several else [compare(log, written[0])]
            res["steps"] = [sum(x[k] for x in r) for k in ("steps_a", "steps_b", "identical_steps")]
            for path in written:
                os.remove(path)
        if times and not several and tp == 1 and os.path.exists(f"{run}/client.csv"):
            gave_up = given_up(f"{run}/client.csv")
            if gave_up and "cancel_after_ns" not in open(found[1]).read():  # the client's --request-timeout-s
                extra_args = [*extra_args, "--request-timeout-s", str(round(min(t for t, _ in gave_up) / 1e9, 2))]
            augur("--num-entries", str(len({c.split("#")[0] for c in adds})), "--output", f"{rep}.csv", *extra_args)
            if gave_up:  # calls and the output tokens they had received, real and augur
                res["given_up"] = [[len(x), sum(n for _, n in x)] for x in (gave_up, given_up(f"{rep}.csv"))]
            real, sim = load(f"{run}/client.csv"), load(f"{rep}.csv")
            if not real or not sim:
                return res  # every client gave up: no call has a full set of times
            mean = lambda rows, m: sum(float(x[m]) for x in rows.values()) / len(rows)
            rate = lambda rows: sum(float(x["output"]) for x in rows.values()) / (
                max(float(x["end_time"]) for x in rows.values()) - min(float(x["arrival"]) for x in rows.values()))
            res["error_pct"] = {m: round(100 * (mean(sim, m) / mean(real, m) - 1), 1) for m in ("TTFT", "TPOT", "latency")}
            res["error_pct"]["throughput"] = round(100 * (rate(sim) / rate(real) - 1), 1)
    except Exception as e:  # one run's trouble must not hide the others' results
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="directories to search for runs")
    p.add_argument("--traces", nargs="+", required=True, help="directories to search for their traces")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--no-times", action="store_true", help="replay only")
    p.add_argument("--no-replay", action="store_true", help="compare the times only")
    p.add_argument("--only", default="", help="only runs whose path matches this regular expression")
    p.add_argument("augur_args", nargs="*", help="after --: more flags for the fresh simulations, to try a setting")
    a = p.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    traces = {}
    for path in {os.path.realpath(x) for d in a.traces for x in glob.glob(f"{d}/**/*.jsonl", recursive=True)}:
        if not re.search(r"\.\d{3,}\.jsonl$", path) and (t := read_trace(path)):  # .<pid>.jsonl: a step log (sps0.2.jsonl is not)
            traces[path] = t
    runs, seen = [], set()
    for log in (x for d in a.runs for x in sorted(glob.glob(f"{d}/**/steps*.jsonl", recursive=True))):
        run, size = os.path.dirname(os.path.abspath(log)), (os.path.basename(log), os.path.getsize(log))
        if re.search(a.only, run) and run not in runs and size not in seen and glob.glob(f"{glob.escape(run)}/server*.log"):  # a copy of a run in another checkout counts once
            runs.append(run)
            seen.add(size)
    print(f"{len(runs)} real runs, {len(traces)} traces", flush=True)
    exact = steps = 0
    with ThreadPoolExecutor(a.jobs) as pool, open(f"{out}/results.jsonl", "w") as f:
        for r in pool.map(lambda x: check(x, traces, out, not a.no_times, not a.no_replay, a.augur_args), runs):
            f.write(json.dumps(r) + "\n")
            s = r.get("steps")
            same = "error" not in r and (a.no_replay or s[0] == s[1] == s[2])
            exact, steps = exact + same, steps + (s[0] if same and s else 0)
            print("ok    " if same else "DIFFER", r["run"], s or "", r.get("error_pct", ""), r.get("error", ""), flush=True)
    print(f"{exact} of {len(runs)} runs " + ("simulated" if a.no_replay else f"identical, {steps} steps"))
    return 0 if exact == len(runs) else 1


if __name__ == "__main__":
    sys.exit(main())
