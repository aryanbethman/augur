"""The client's side of a run: calls it gives up on (vLLM aborts them) and a cap on calls in flight."""

import csv
import json
import random

import pytest

from augur import cli

SMALL = ["--model", "Qwen/Qwen3-1.7B", "--block-size", "16", "--num-gpu-blocks", "600", "--max-num-seqs", "16", "--max-model-len", "8192",
         "--max-num-batched-tokens", "512", "--quiet"]
FIXED = ["--cost", "fixed", "--fixed-step-ms", "8", "--fixed-per-token-us", "15"]
MOE_DP = ["--model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--hardware", "RTXPRO6000", "--hbm-gb", "96", "--dp", "2",
          "--enable-expert-parallel"]


@pytest.fixture(scope="module")
def impatient(workload, tmp_path_factory):
    """The synthetic trace, where two calls in five are given up after 1 ms to 4 s."""
    rng = random.Random(3)
    path = tmp_path_factory.mktemp("impatient") / "trace.jsonl"
    with open(workload) as f, open(path, "w") as g:
        for d in map(json.loads, f):
            if rng.random() < 0.4:
                d["cancel_after_ns"] = int(10 ** rng.uniform(6, 9.6))
            g.write(json.dumps(d) + "\n")
    return str(path)


def simulate(monkeypatch, tmp_path, *args):
    """(engines, coordinator, CSV rows) of an in-process run."""
    kept = {}
    real = cli._summary

    def keep(a, rec, coord, engines, *rest):
        kept.update(coord=coord, engines=engines, summary=real(a, rec, coord, engines, *rest))
        return kept["summary"]
    monkeypatch.setattr(cli, "_summary", keep)
    out = tmp_path / "out.csv"
    assert cli.main([*args, "--output", str(out)]) == 0
    with open(out) as f:
        return kept["engines"], kept["coord"], list(csv.DictReader(f))


CONFIGS = {
    "sync": FIXED + ["--no-async-scheduling"],
    "async": FIXED,
    "ngram async": FIXED + ["--num-speculative-tokens", "3"],
    "tables, two engines": ["--hardware", "RTX4060Ti", "--cost", "tables", "--engines", "2", "--router", "cache-aware"],
    "kv offload": FIXED + ["--kv-offload-gib", "1", "--kv-offload-gbps", "2"],
    "kv offload, contention": FIXED + ["--kv-offload-gib", "1", "--kv-offload-gbps", "2", "--contention", "on"],
    "prefill/decode sync": FIXED + ["--prefill-engines", "1", "--decode-engines", "2", "--pd-link-bw", "0.5",
                                    "--no-async-scheduling"],
    "prefill/decode async": FIXED + ["--prefill-engines", "2", "--decode-engines", "1", "--pd-link-bw", "0.5"],
    "dp2 sync": MOE_DP + ["--no-async-scheduling"],
    "dp2 async": MOE_DP,
}


@pytest.mark.parametrize("config", CONFIGS)
def test_a_given_up_call_leaves_nothing_behind(monkeypatch, tmp_path, impatient, config):
    engines, coord, rows = simulate(monkeypatch, tmp_path, *SMALL, *CONFIGS[config], "--workload", impatient)
    with open(impatient) as f:
        limit = {i: d.get("cancel_after_ns") for i, d in enumerate(map(json.loads, f))}
    assert len(rows) == len(limit)
    gone = [r for r in rows if r["cancelled"] == "1"]
    assert 5 < len(gone) < len(rows)
    for r in rows:
        t = limit[int(r["request id"])]
        if r["cancelled"] == "1":  # it ends when the client gave up, with what had reached the client by then
            assert int(r["latency"]) == t
            assert int(r["TTFT"]) <= t
        else:
            assert t is None or int(r["latency"]) <= t
    for e in engines:  # vLLM holds no request and no block of any of them
        sch = e.core.scheduler
        assert not sch.requests and not sch.running and not len(sch.waiting)
        pool = sch.kv_cache_manager.block_pool
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1  # all but the null block
    assert not coord._records and not coord._call_engine


def test_a_timeout_nobody_reaches_changes_nothing(monkeypatch, tmp_path, workload):
    base = [*SMALL, *FIXED, "--workload", workload]
    _, _, rows = simulate(monkeypatch, tmp_path, *base)
    _, _, patient = simulate(monkeypatch, tmp_path, *base, "--request-timeout-s", "100000", "--max-concurrency", "1000")
    assert patient == rows and "cancelled" not in rows[0]


def test_giving_up_frees_room_for_the_others(monkeypatch, tmp_path, workload):
    base = [*SMALL, *FIXED, "--workload", workload]
    _, _, rows = simulate(monkeypatch, tmp_path, *base)
    _, coord, cut = simulate(monkeypatch, tmp_path, *base, "--request-timeout-s", "3")
    kept = {r["request id"] for r in cut if r["cancelled"] == "0"}
    assert 0 < len(kept) < len(rows)
    ttft = lambda rs: sum(int(r["TTFT"]) for r in rs if r["request id"] in kept)
    assert ttft(cut) < ttft(rows)


def test_a_session_ends_with_the_call_it_gave_up_on(monkeypatch, tmp_path):
    trace = tmp_path / "s.jsonl"
    call = {"input_toks": 64, "output_toks": 20, "tool_duration_ns": 0}
    trace.write_text(json.dumps({"session_id": "s", "arrival_time_ns": 0,
                                 "sub_requests": [call, {**call, "cancel_after_ns": 50_000_000}, call]}) + "\n")
    _, coord, rows = simulate(monkeypatch, tmp_path, *SMALL, *FIXED, "--workload", str(trace))
    assert [r["cancelled"] for r in rows] == ["0", "1"]
    assert not coord._sessions


@pytest.mark.parametrize("cap", [1, 4])
def test_max_concurrency_caps_the_calls_in_flight(monkeypatch, tmp_path, workload, cap):
    _, coord, rows = simulate(monkeypatch, tmp_path, *SMALL, *FIXED, "--workload", workload, "--max-concurrency", str(cap))
    edges = sorted([(int(r["arrival"]), 1) for r in rows] + [(int(r["end_time"]), -1) for r in rows],
                   key=lambda e: (e[0], e[1]))
    now = peak = 0
    for _, d in edges:
        now += d
        peak = max(peak, now)
    assert peak == cap
    ids = [int(r["request id"]) for r in sorted(rows, key=lambda r: int(r["arrival"]))]
    assert ids == sorted(ids)  # first come, first served
    assert len(coord.client_waits_ns) == len(rows) and max(coord.client_waits_ns) > 0


def test_a_call_waiting_for_a_slot_has_not_started_its_timeout(monkeypatch, tmp_path):
    trace = tmp_path / "t.jsonl"
    trace.write_text("".join(json.dumps({"input_toks": 64, "output_toks": 50, "arrival_time_ns": i}) + "\n" for i in range(4)))
    _, _, rows = simulate(monkeypatch, tmp_path, *SMALL, *FIXED, "--workload", str(trace), "--max-concurrency", "1",
                          "--request-timeout-s", "1")
    assert "cancelled" not in rows[0]  # each takes ~0.5 s, the last starts at ~1.5 s
    assert int(rows[3]["arrival"]) > 1_000_000_000


@pytest.mark.parametrize("bad", [["--max-concurrency", "0"], ["--request-timeout-s", "-1"]])
def test_limits_must_be_positive(bad, workload, capsys):
    assert cli.main([*SMALL, *FIXED, "--workload", workload, *bad]) == 2
    assert "must be positive" in capsys.readouterr().err


@pytest.mark.parametrize("config", ["sync", "async", "ngram async", "kv offload", "prefill/decode sync", "prefill/decode async"])
def test_a_run_with_calls_given_up_replays_its_own_log_exactly(monkeypatch, tmp_path, impatient, config):
    from augur.verify.replay import compare_runs, compare
    args = [*SMALL, *CONFIGS[config], "--workload", impatient]
    _, _, rows = simulate(monkeypatch, tmp_path, *args, "--step-log-vllm", str(tmp_path / "orig"))
    several = "--prefill-engines" in args
    log = str(tmp_path / "orig") if several else str(next(tmp_path.glob("orig.*.jsonl")))
    _, _, again = simulate(monkeypatch, tmp_path, *args, "--replay-durations", log, "--step-log-vllm", str(tmp_path / "rep"))
    results = compare_runs(log, str(tmp_path / "rep")) if several else {0: compare(log, str(next(tmp_path.glob("rep.*.jsonl"))))}
    for engine, r in results.items():
        assert r["steps_a"] == r["steps_b"] == r["identical_steps"] > 0, (engine, r)
    # the log knows what the engine did: a call whose last token was on its way when the client left counts as finished
    gone = [sum(r["cancelled"] == "1" for r in rs) for rs in (again, rows)]
    assert 0 < gone[0] <= gone[1]


def test_calls_given_up_together_are_freed_in_the_logged_order(monkeypatch, tmp_path):
    """vLLM frees the requests of one abort message in a set's order, which decides whose cached blocks go first."""
    from augur.verify import hooks
    from augur.verify.replay import ReplayWorkload

    trace, log = tmp_path / "trace.jsonl", tmp_path / "log.jsonl"
    trace.write_text("".join(json.dumps({"input_toks": 32, "output_toks": 9, "arrival_time_ns": i}) + "\n" for i in range(3)))
    written = []
    sched = hooks.LoggingScheduler.__new__(hooks.LoggingScheduler)
    freed = [type("R", (), {"request_id": f"req_{i}"}) for i in (2, 0, 1)]
    monkeypatch.setattr(hooks.Scheduler, "finish_requests", lambda self, ids, status: freed)
    monkeypatch.setattr(sched, "_logger", lambda: type("L", (), {"write": staticmethod(written.append)}), raising=False)
    monkeypatch.setattr(hooks, "CLOCK", lambda phase: 1000)
    sched.finish_requests(["req_0", "req_1", "req_2"], hooks.RequestStatus.FINISHED_ABORTED)
    adds = [{"ev": "add", "t": i, "rid": f"req_{i}", "prompt": 32} for i in range(3)]
    log.write_text("".join(json.dumps(e) + "\n" for e in [*adds, *written]))
    calls = list(ReplayWorkload(str(trace), log_path=str(log)).entries())
    assert [c.call_id for c in sorted(calls, key=lambda c: c.abort_ns)] == ["req_2", "req_0", "req_1"]
