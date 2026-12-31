"""--workers N gives the output of --workers 1, byte for byte (augur.sim.parallel)."""

import glob
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

BASE = ["--model", "Qwen/Qwen3-1.7B", "--engines", "6", "--block-size", "16", "--num-gpu-blocks", "600", "--max-num-seqs", "16",
        "--max-model-len", "8192", "--max-num-batched-tokens", "512", "--step-cpu-us", "300", "--quiet"]
FIXED = ["--cost", "fixed", "--fixed-step-ms", "8", "--fixed-per-token-us", "15"]
TABLES = ["--hardware", "RTX4060Ti", "--cost", "tables"]
DP = ["--model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--hardware", "RTXPRO6000", "--hbm-gb", "96", "--dp", "2",
      "--enable-expert-parallel"]  # a DP group is in one worker
PD = ["--prefill-engines", "2", "--decode-engines", "4"]
TIMING = ("wall_s", "vllm_step_cpu_ms_per_step")


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    """Agent sessions whose turns extend the previous prompt, with tool waits from none to long."""
    rng = random.Random(1)
    path = tmp_path_factory.mktemp("sessions") / "sessions.jsonl"
    with open(path, "w") as f:
        for s in range(10):
            prompt, subs = [rng.randrange(1000, 100_000) for _ in range(300)], []
            for _ in range(5):
                out = [rng.randrange(1000, 100_000) for _ in range(30)]
                subs.append({"input_toks": len(prompt), "output_toks": len(out), "input_tok_ids": prompt,
                             "output_tok_ids": out, "tool_duration_ns": rng.choice([0, 20_000_000, 400_000_000])})
                prompt = prompt + out + [rng.randrange(1000, 100_000) for _ in range(80)]
            f.write(json.dumps({"session_id": f"s{s}", "arrival_time_ns": s * 30_000_000, "sub_requests": subs}) + "\n")
    return str(path)


@pytest.fixture(scope="module")
def lengths(workload, tmp_path_factory):
    """The flat trace without token ids: every prompt is filler, which the workers draw themselves."""
    path = tmp_path_factory.mktemp("lengths") / "lengths.jsonl"
    with open(workload) as f, open(path, "w") as g:
        for d in map(json.loads, f):
            d.pop("input_tok_ids")
            g.write(json.dumps(d) + "\n")
    return str(path)


def waits_for_kv(args) -> bool:
    return "--kv-offload-gib" in args or "--prefill-engines" in args


def run(tmp_path, workers, workload, *args):
    d = tmp_path / f"w{workers}"
    d.mkdir()
    cmd = [sys.executable, "-m", "augur.cli", *BASE, *args, "--workload", workload, "--workers", str(workers),
           "--output", str(d / "out.csv"), "--step-log", str(d / "steps.csv"), "--step-log-vllm", str(d / "vllm")]
    p = subprocess.run(cmd, check=True, capture_output=True, text=True, env=dict(os.environ, VLLM_LOGGING_LEVEL="WARNING"))
    summary = json.loads(p.stdout[p.stdout.rindex("\n{") + 1:])
    for k in TIMING:
        summary.pop(k)
    logs = {os.path.basename(f).split(".")[1]: open(f, "rb").read() for f in glob.glob(str(d / "vllm.e*.jsonl"))}
    if waits_for_kv(args):
        # An engine waiting for a transfer is polled at every event of its process, so one process counts more empty
        # steps (in `steps` and in vLLM's own log); nothing else differs.
        summary.pop("steps")
        for g in summary.get("engine_groups", ()):
            g.pop("steps")
        logs = {}
    return (d / "out.csv").read_bytes(), (d / "steps.csv").read_bytes(), summary, logs


CASES = {
    "round-robin sync": ("flat", FIXED + ["--router", "round-robin", "--no-async-scheduling"]),
    "round-robin async tables": ("flat", TABLES + ["--router", "round-robin", "--async-scheduling"]),
    "power-of-two async sessions": ("sessions", FIXED + ["--router", "power-of-two", "--async-scheduling"]),
    "cache-aware sync sessions": ("sessions", FIXED + ["--router", "cache-aware", "--no-async-scheduling"]),
    "least-loaded sync sessions": ("sessions", FIXED + ["--router", "least-loaded", "--no-async-scheduling"]),
    "least-loaded sync slow cpu sessions": ("sessions", FIXED + ["--router", "least-loaded", "--no-async-scheduling",
                                                                 "--step-cpu-us", "3000", "--engines", "3", "--fixed-step-ms", "1"]),
    "least-loaded sync flat": ("flat", FIXED + ["--router", "least-loaded", "--no-async-scheduling", "--step-cpu-us", "2000"]),
    "least-loaded async flat": ("flat", FIXED + ["--router", "least-loaded", "--async-scheduling"]),
    "dp2 sync flat": ("flat", DP + ["--router", "round-robin", "--no-async-scheduling"]),
    "dp2 async least-loaded sessions": ("sessions", DP + ["--router", "least-loaded", "--async-scheduling"]),
    "kv-aware async flat": ("flat", FIXED + ["--router", "kv-aware", "--async-scheduling"]),
    "kv-aware many calls in one front end delay": ("flat", FIXED + ["--router", "kv-aware", "--frontend-latency-ms", "60"]),
    "kv-aware sync sessions, slow front end": ("sessions", FIXED + ["--router", "kv-aware", "--no-async-scheduling",
                                                                     "--frontend-latency-ms", "25"]),
    # a call that ends early in a window sends its session's next one, which must not see the loads of the window's end
    "least-loaded async sessions, slow front end": ("sessions", FIXED + ["--router", "least-loaded", "--async-scheduling",
                                                                         "--frontend-latency-ms", "25"]),
    "kv-aware no front end delay": ("sessions", FIXED + ["--router", "kv-aware", "--frontend-latency-ms", "0"]),
    "timeout capped least-loaded, slow front end": ("flat", FIXED + ["--router", "least-loaded", "--request-timeout-s", "1",
                                                                     "--max-concurrency", "9", "--frontend-latency-ms", "40"]),
    "sharing-aware async sessions": ("sessions", TABLES + ["--router", "sharing-aware", "--async-scheduling"]),
    "round-robin filler prompts": ("lengths", FIXED + ["--router", "round-robin", "--filler-vocab", "150000"]),
    "cache-aware filler prompts": ("lengths", FIXED + ["--router", "cache-aware", "--filler-vocab", "150000"]),
    "kv offload sync sessions": ("sessions", FIXED + ["--router", "cache-aware", "--no-async-scheduling",
                                                      "--block-size", "16", "--num-gpu-blocks", "70", "--max-model-len", "1024", "--kv-offload-gib", "0.05",
                                                      "--kv-offload-gbps", "25"]),
    "kv offload async sessions": ("sessions", FIXED + ["--router", "power-of-two", "--async-scheduling",
                                                       "--block-size", "16", "--num-gpu-blocks", "70", "--max-model-len", "1024", "--kv-offload-gib", "0.05",
                                                       "--kv-offload-gbps", "25"]),
    "capped round-robin flat": ("flat", FIXED + ["--router", "round-robin", "--max-concurrency", "12"]),
    "capped least-loaded sync sessions": ("sessions", FIXED + ["--router", "least-loaded", "--no-async-scheduling",
                                                                "--max-concurrency", "4"]),
    "timeout round-robin sync": ("flat", FIXED + ["--router", "round-robin", "--no-async-scheduling",
                                                  "--request-timeout-s", "1.5"]),
    "timeout power-of-two sessions": ("sessions", FIXED + ["--router", "power-of-two", "--request-timeout-s", "0.35"]),
    "timeout least-loaded sync": ("flat", FIXED + ["--router", "least-loaded", "--no-async-scheduling",
                                                   "--request-timeout-s", "1.5", "--step-cpu-us", "2000"]),
    "timeout capped kv-aware": ("flat", FIXED + ["--router", "kv-aware", "--request-timeout-s", "1", "--max-concurrency", "9"]),
    "timeout in the front end": ("flat", FIXED + ["--router", "power-of-two", "--request-timeout-s", "0.02",
                                                   "--frontend-us-per-token", "100"]),
    "mixed engines least-loaded sync": ("sessions", FIXED + ["--router", "least-loaded", "--no-async-scheduling",
                                                              "--engine-group", "2 --fixed-step-ms 3 --num-gpu-blocks 900",
                                                              "--engine-group", "3 --step-time-scale 1.5"]),
    "mixed gpus async": ("flat", ["--router", "cache-aware", "--engine-group", "2 --hardware RTX4060Ti",
                                  "--engine-group", "2 --hardware H100 --cost roofline --max-num-seqs 64"]),
    "sticky no delivery wait": ("sessions", FIXED + ["--router", "sticky-least-loaded", "--delivery-latency-ms", "0.5",
                                                       "--frontend-latency-ms", "0"]),
    "pd sync flat": ("flat", FIXED + PD + ["--router", "least-loaded", "--no-async-scheduling"]),
    "pd async sessions": ("sessions", FIXED + PD + ["--router", "least-loaded", "--async-scheduling"]),
    "pd sync round-robin sessions": ("sessions", FIXED + PD + ["--router", "round-robin", "--no-async-scheduling"]),
    "pd tables cache-aware sessions": ("sessions", TABLES + PD + ["--router", "cache-aware"]),
    "pd power-of-two async flat": ("flat", FIXED + PD + ["--router", "power-of-two"]),
    "pd kv-aware sessions": ("sessions", FIXED + PD + ["--router", "kv-aware"]),
    "pd slow link": ("sessions", FIXED + PD + ["--router", "cache-aware", "--pd-link-bw", "0.05"]),
    "pd short of blocks sync": ("flat", FIXED + PD + ["--router", "least-loaded", "--no-async-scheduling", "--num-gpu-blocks", "270",
                                                      "--max-model-len", "4096", "--pd-link-bw", "0.2"]),
    "pd short of blocks async": ("flat", FIXED + PD + ["--router", "least-loaded", "--num-gpu-blocks", "270",
                                                       "--max-model-len", "4096", "--pd-link-bw", "0.2"]),
    "pd instant front end": ("sessions", FIXED + PD + ["--router", "sticky-least-loaded", "--delivery-latency-ms", "0.5",
                                                       "--frontend-latency-ms", "0"]),
    "pd capped sessions": ("sessions", FIXED + PD + ["--router", "least-loaded", "--max-concurrency", "4"]),
    "pd filler prompts": ("lengths", FIXED + PD + ["--router", "cache-aware", "--filler-vocab", "150000"]),
    "pd speculation": ("flat", FIXED + PD + ["--router", "round-robin", "--num-speculative-tokens", "3"]),
    "pd recorded speculation": ("sessions", FIXED + PD + ["--router", "round-robin", "--num-speculative-tokens", "3",
                                                          "--no-async-scheduling"]),
    "pd kv offload sessions": ("sessions", FIXED + PD + ["--router", "cache-aware", "--num-gpu-blocks", "70", "--max-model-len", "1024",
                                                         "--kv-offload-gib", "0.05", "--kv-offload-gbps", "25"]),
    "pd mixed engines sync": ("sessions", FIXED + PD + ["--router", "least-loaded", "--no-async-scheduling",
                                                        "--engine-group", "3 --fixed-step-ms 3 --num-gpu-blocks 900",
                                                        "--engine-group", "3 --step-time-scale 1.5"]),
}


@pytest.mark.parametrize("case", CASES)
def test_three_workers_match_one_process(tmp_path, workload, sessions, lengths, case):
    kind, args = CASES[case]
    wl = {"flat": workload, "sessions": sessions, "lengths": lengths}[kind]
    with ThreadPoolExecutor(2) as pool:  # the two runs are independent: start-up of one overlaps the other
        one, three = pool.map(lambda w: run(tmp_path, w, wl, *args), (1, 3))
    assert three[0] == one[0]  # the result CSV
    assert three[1] == one[1]  # the step log
    assert three[2] == one[2]  # the printed summary
    assert three[3] == one[3] and (one[3] or waits_for_kv(args))  # vLLM's own step logs


def test_workers_refuse_what_they_cannot_split(tmp_path, workload):
    def refused(extra):
        return subprocess.run([sys.executable, "-m", "augur.cli", *BASE, *FIXED, *extra, "--workload", workload,
                               "--workers", "2"], capture_output=True, text=True)
    pd = ["--prefill-engines", "1", "--decode-engines", "2"]
    with ThreadPoolExecutor(3) as pool:
        for p in pool.map(refused, ([*pd, "--pd-contention", "decode"], [*pd, "--request-timeout-s", "5"],
                                    [*pd, "--pd-link-latency-ns", "0"])):
            assert p.returncode == 2 and "--workers > 1 does not support" in p.stderr


def test_workers_stop_at_a_token_step_shorter_than_they_rely_on(monkeypatch):
    """A step that only waits for KV may be shorter: it gives no token."""
    from types import SimpleNamespace

    from augur.cost import SeqWork, StepShape
    from augur.sim import parallel
    monkeypatch.setattr(parallel.Coordinator, "_log_step", lambda self, eng, start, ns, sh: None)
    shard = object.__new__(parallel._Shard)
    eng = SimpleNamespace(async_sched=False, ctx=SimpleNamespace(gpu_floor_ns=500_000, cpu_fixed_ns=300_000))
    token = StepShape(seqs=(SeqWork(1, 64, True),))
    shard._log_step(eng, 0, 96, StepShape(seqs=()))
    shard._log_step(eng, 0, 800_000, token)
    with pytest.raises(RuntimeError, match="--workers 1"):
        shard._log_step(eng, 0, 799_999, token)


@pytest.mark.parametrize("why", ["last_preempted", "stores_left", "last_kv_report"])
def test_an_engine_sleeps_after_an_empty_step(monkeypatch, why):
    """vLLM's loop sleeps 1 ms then; an event on another engine must not end the sleep, or the result depends on which
    engines share a process."""
    from types import SimpleNamespace

    from augur.sim import coordinator as c
    stepped = []
    monkeypatch.setattr(c.Coordinator, "_step_async", lambda self, eng: stepped.append(self.now))
    for hook in ("_poll_when_transfers_finish", "_replay_spin"):
        monkeypatch.setattr(c.Coordinator, hook, lambda self, eng: None)
    eng = SimpleNamespace(busy=False, async_sched=True, batch_finish=[1], asleep_until=0, wake_at=None,
                          spec=SimpleNamespace(data_parallel_size=1, kv_role=None), vllm_engine_id="e", engine_id=0,
                          core=SimpleNamespace(scheduler=SimpleNamespace(requests={1: 1}, has_requests=lambda: True)),
                          ctx=SimpleNamespace(last_preempted=why == "last_preempted", last_kv_report=why == "last_kv_report",
                                              cost=object(), offload=SimpleNamespace(stores_left=why == "stores_left")))
    coord = c.Coordinator([eng], None, SimpleNamespace(entries=lambda: iter(())))
    coord.now = 5_000_000
    coord._sleep_after_empty_step(eng)
    for coord.now in (5_000_000, 5_400_000, 5_999_999, 6_000_000):
        coord._start_steps()
    assert stepped == [6_000_000] and coord._q[0].t == 6_000_000
