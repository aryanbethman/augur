"""LMCache's own connector and cache manager inside augur (augur.sim.lmcache). Skipped without the lmcache package."""

import csv
import glob
import json
import random

import pytest

pytest.importorskip("lmcache.integration.vllm.lmcache_mp_connector")

from augur import cli  # noqa: E402
from augur.sim.lmcache import mismatch  # noqa: E402
from augur.verify.replay import compare  # noqa: E402

pytestmark = pytest.mark.skipif(mismatch() is not None, reason=str(mismatch()))

BASE = ["--model", "Qwen/Qwen3-1.7B", "--cost", "fixed", "--fixed-step-ms", "8", "--block-size", "16", "--num-gpu-blocks", "300", "--max-num-seqs", "16",
        "--max-model-len", "4096", "--max-num-batched-tokens", "2048", "--quiet", "--kv-offload-gbps", "12"]
GIB_PER_CHUNK = 256 * 2 * 28 * 8 * 128 * 2 / 2**30  # Qwen3-1.7B: K and V, 28 layers, 8 heads of 128, bf16
CHUNKS = 8  # full 256-token chunks in a session's last prompt (2,260 tokens)


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    """Twelve agent sessions of five calls, each extending the last prompt, more than the GPU's 300 blocks hold."""
    rng = random.Random(1)
    path = tmp_path_factory.mktemp("lmcache") / "sessions.jsonl"
    with open(path, "w") as f:
        for s in range(12):
            prompt, subs = [rng.randrange(1000, 100_000) for _ in range(900)], []
            for _ in range(5):
                out = [rng.randrange(1000, 100_000) for _ in range(40)]
                subs.append({"input_toks": len(prompt), "output_toks": 40, "input_tok_ids": prompt, "output_tok_ids": out,
                             "tool_duration_ns": rng.choice([0, 300_000_000, 2_000_000_000])})
                prompt = prompt + out + [rng.randrange(1000, 100_000) for _ in range(300)]
            f.write(json.dumps({"session_id": f"s{s}", "arrival_time_ns": s * 100_000_000, "sub_requests": subs}) + "\n")
    return str(path)


def simulate(monkeypatch, tmp_path, *args):
    kept = {}
    real = cli._summary

    def keep(a, rec, coord, engines, *rest):
        kept.update(engines=engines, summary=real(a, rec, coord, engines, *rest))
        return kept["summary"]
    monkeypatch.setattr(cli, "_summary", keep)
    out = tmp_path / "out.csv"
    assert cli.main([*BASE, *args, "--output", str(out)]) == 0
    with open(out) as f:
        return kept["engines"], kept["summary"], list(csv.DictReader(f))


def settled(engines):
    """Nothing is left locked, half-written or held once the run is over, on either side."""
    for e in engines:
        e.lmcache_server.advance(e.lmcache_server.now + 10**12)
        l1 = e.lmcache_server.l1
        assert l1.get_staging_memory_usage() == 0
        assert all(not o.read_lock.is_locked() for o in l1._objects.values())
        assert e.lmcache_server.pool.used == sum(o.memory_obj.size for o in l1._objects.values())
        assert not e.core.scheduler.requests
        pool = e.core.scheduler.kv_cache_manager.block_pool
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize("mode", ["--async-scheduling", "--no-async-scheduling"])
def test_lmcache_serves_what_the_gpu_forgot(monkeypatch, tmp_path, sessions, mode):
    _, plain, _ = simulate(monkeypatch, tmp_path, "--workload", sessions, mode)
    engines, s, rows = simulate(monkeypatch, tmp_path, "--workload", sessions, mode, "--lmcache-gib", "4")
    connector = engines[0].core.scheduler.connector
    assert type(connector).__module__ == "lmcache.integration.vllm.lmcache_mp_connector"
    assert s["lmcache"]["stored_tokens"] == 12 * CHUNKS * 256  # each full prompt chunk once, however often it is reused
    assert s["lmcache"]["loaded_tokens"] > 0 and s["lmcache"]["eviction_passes"] == 0
    assert s["prefix_hit_rate"] > plain["prefix_hit_rate"] + 0.1
    assert len(rows) == 60
    settled(engines)


def test_a_small_cache_evicts_and_a_tiny_one_drops(monkeypatch, tmp_path, sessions):
    roomy = simulate(monkeypatch, tmp_path, "--workload", sessions, "--lmcache-gib", "4")[1]
    engines, small, _ = simulate(monkeypatch, tmp_path, "--workload", sessions, "--lmcache-gib", str(40 * GIB_PER_CHUNK))
    assert small["lmcache"]["eviction_passes"] > 0
    assert small["prefix_hit_rate"] < roomy["prefix_hit_rate"]
    settled(engines)
    engines, tiny, _ = simulate(monkeypatch, tmp_path, "--workload", sessions, "--lmcache-gib", str(4 * GIB_PER_CHUNK))
    assert tiny["lmcache"]["dropped_tokens"] > 0  # LMCache drops a store that finds no room between two eviction passes
    settled(engines)


def test_engines_sharing_a_server_load_each_others_prefixes(monkeypatch, tmp_path):
    prompt = [random.Random(2).randrange(1000, 100_000) for _ in range(1030)]
    trace = tmp_path / "same.jsonl"
    trace.write_text("".join(json.dumps({"input_toks": 1030, "output_toks": 4, "input_tok_ids": prompt,
                                         "arrival_time_ns": i * 2_000_000_000}) + "\n" for i in range(2)))
    args = ("--workload", str(trace), "--engines", "2", "--router", "round-robin", "--lmcache-gib", "1")
    _, apart, _ = simulate(monkeypatch, tmp_path, *args)
    engines, shared, rows = simulate(monkeypatch, tmp_path, *args, "--lmcache-engines-per-server", "2")
    assert (apart["lmcache"]["servers"], shared["lmcache"]["servers"]) == (2, 1)
    assert (apart["lmcache"]["loaded_tokens"], shared["lmcache"]["loaded_tokens"]) == (0, 1024)
    assert rows[1]["instance id"] == "1" and int(rows[1]["TTFT"]) < int(rows[0]["TTFT"]) + 60_000_000
    settled(engines)


def test_a_load_takes_the_link_and_the_lookup_time(monkeypatch, tmp_path):
    """One engine, its GPU cache too small to keep the first prompt: the second one's first token waits for the load."""
    rng = random.Random(3)
    a, b = ([rng.randrange(1000, 100_000) for _ in range(1040)] for _ in range(2))
    trace = tmp_path / "aba.jsonl"
    trace.write_text("".join(json.dumps({"input_toks": 1040, "output_toks": 1, "input_tok_ids": p, "arrival_time_ns": t * 10**9})
                             + "\n" for t, p in enumerate((a, b, a))))
    base = ("--workload", str(trace), "--block-size", "16", "--num-gpu-blocks", "70", "--max-model-len", "1100", "--lmcache-gib", "1", "--no-async-scheduling",
            "--step-cpu-us", "0", "--frontend-latency-ms", "0", "--frontend-us-per-token", "0", "--delivery-latency-ms", "0")
    ttft = {}
    for gbps in ("1", "10"):
        _, s, rows = simulate(monkeypatch, tmp_path, *base, "--kv-offload-gbps", gbps, "--lmcache-rpc-us", "500")
        loaded = s["lmcache"]["loaded_tokens"]
        assert 900 < loaded <= 1024  # all but what the GPU still held
        ttft[gbps] = int(rows[2]["TTFT"])
    move = loaded * 2 * 28 * 8 * 128 * 2  # bytes = ns at 1 GB/s
    assert ttft["1"] - ttft["10"] == pytest.approx(move * 0.9, abs=10)
    assert ttft["1"] == pytest.approx(1_000_000 + 250_000 + move + 8_000_000, abs=10)  # lookup, request, copy, one step


def test_calls_given_up_leave_no_lock(monkeypatch, tmp_path, sessions):
    engines, s, _ = simulate(monkeypatch, tmp_path, "--workload", sessions, "--lmcache-gib", "4", "--kv-offload-gbps", "1",
                             "--request-timeout-s", "0.5")
    assert s["cancelled"]["calls"] > 3
    settled(engines)


@pytest.mark.parametrize("flags, why", [
    (["--kv-offload-gib", "1"], "does not support --kv-offload-gib"),
    (["--prefill-engines", "1", "--decode-engines", "1"], "does not support prefill/decode"),
    (["--lmcache-chunk-size", "100"], "a multiple of --block-size"),
    (["--lmcache-extra-config", '{"lmcache.mp.lazy_offload": true}'], "does not model lmcache.mp.lazy_offload"),
])
def test_what_it_cannot_do_is_refused(capsys, sessions, flags, why):
    assert cli.main([*BASE, "--workload", sessions, "--lmcache-gib", "1", *flags]) == 2
    assert why in capsys.readouterr().err


@pytest.mark.parametrize("policy", ["LRU", "ARC"])
def test_the_eviction_policy_is_lmcaches_own(monkeypatch, tmp_path, sessions, policy):
    engines, s, rows = simulate(monkeypatch, tmp_path, "--workload", sessions, "--lmcache-gib", str(40 * GIB_PER_CHUNK), "--lmcache-eviction", policy)
    assert policy in type(engines[0].lmcache_server.evictor._eviction_policy).__name__.upper()
    assert s["lmcache"]["eviction_passes"] > 0 and len(rows) == 60
    settled(engines)


@pytest.mark.parametrize("mode", ["--async-scheduling", "--no-async-scheduling"])
@pytest.mark.parametrize("gib", ["4", str(40 * GIB_PER_CHUNK)], ids=["roomy", "evicting"])
def test_a_logged_run_replays_step_for_step(monkeypatch, tmp_path, sessions, mode, gib):
    args = ("--workload", sessions, mode, "--lmcache-gib", gib, "--kv-offload-gbps", "2")
    engines, s, _ = simulate(monkeypatch, tmp_path, *args, "--step-log-vllm", str(tmp_path / "first"))
    assert s["lmcache"]["loaded_tokens"] > 0
    (log,) = glob.glob(str(tmp_path / "first.*.jsonl"))
    assert sum(len(json.loads(line).get("look", ())) for line in open(log)) >= 60  # every call asks once at least
    # the cache itself plays no part in a replay: a tiny one gives the same steps
    engines, again, _ = simulate(monkeypatch, tmp_path, *args[:-3], str(4 * GIB_PER_CHUNK), "--replay-durations", log,
                                 "--step-log-vllm", str(tmp_path / "again"))
    (log2,) = glob.glob(str(tmp_path / "again.*.jsonl"))
    result = compare(log, log2)
    assert result["first_difference"] is None and result["identical_steps"] > 200, result
    assert again["lmcache"]["loaded_tokens"] == s["lmcache"]["loaded_tokens"]


def test_a_log_without_the_answers_is_refused(capsys, monkeypatch, tmp_path, sessions):
    simulate(monkeypatch, tmp_path, "--workload", sessions, "--step-log-vllm", str(tmp_path / "plain"))
    (log,) = glob.glob(str(tmp_path / "plain.*.jsonl"))
    assert cli.main([*BASE, "--workload", sessions, "--lmcache-gib", "1", "--replay-durations", log]) == 2
    assert "LMCache's answers" in capsys.readouterr().err
