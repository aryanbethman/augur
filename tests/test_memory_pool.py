"""One CXL pool shared by several engines (augur.sim.tiers.MemoryPool, --kv-tier-shared-by): first the pool under two
engines' tiers with hand-set clocks, then whole runs."""

import csv
import threading

import numpy as np
import pytest
from vllm.v1.kv_offload.base import LookupResult, ReqContext

from augur import cli
from augur.sim.tiers import SharedMemoryTier, register_clock
from tests.test_tiers import BASE, CHUNK, N_SESSIONS, N_TURNS, Clock, ParentContext, job, sessions  # noqa: F401

LINK, LAT = 10.0, 5_000  # GB/s of each engine's own link (a chunk in 100 us) and ns
CTX = ReqContext(req_id="r")
_pool_ids = iter(range(1_000_000))


def pool_of(engines=2, capacity=4, pool_gbps=None):
    """The tiers of ``engines`` engines over one new pool, and their clocks."""
    key, out = f"test-pool-{next(_pool_ids)}", []
    for _ in range(engines):
        clock = Clock(now_ns=0, tier_clock_ns=0, tiers=[])
        register_clock(f"pool-clock-{id(clock)}", clock)
        view = memoryview(np.zeros((8, CHUNK), dtype=np.int8))
        of_vllm = ({"primary_kv_view": view} if ParentContext is None
                   else {"parent_ctx": ParentContext(lock=threading.Lock(), kv_view=view)})
        out.append((SharedMemoryTier(offloading_spec=None, **of_vllm, tier_type="SharedMemoryTier", name="cxl",
                                     capacity_bytes=capacity * CHUNK, gbps=LINK, latency_ns=LAT,
                                     clock=f"pool-clock-{id(clock)}", pool=key, pool_gbps=pool_gbps), clock))
    return out


def at(engine, now, lands=None):
    """Put an engine's clock at the start of a step (``lands``: at the step's outputs, which land later)."""
    engine[1].now_ns, engine[1].tier_clock_ns = now, now if lands is None else lands
    return engine[0]


def store(engine, keys, now, lands=None):
    j = job(keys)
    at(engine, now, lands).submit_store(j)
    return j


def load(engine, keys, now):
    j = job(keys, promotion=True)
    at(engine, now).submit_load(j)
    return j


def finished(engine, now):
    return {r.job_id: r for r in at(engine, now).get_finished_jobs()}


def hit(engine, key, now):
    return at(engine, now).lookup(key, CTX) is LookupResult.HIT


def test_what_one_engine_stored_the_other_finds_once_it_is_written():
    a, b = pool_of()
    store(a, ["x"], 0)
    assert not hit(b, "x", 104_999)
    assert hit(b, "x", 105_000)
    j = load(b, ["x"], 200_000)
    assert finished(b, 304_999) == {}
    assert finished(b, 305_000)[j.job_id].success


def test_a_chunk_is_written_once_however_many_engines_store_it():
    a, b = pool_of()
    store(a, ["x"], 0)
    j = store(b, ["x", "y"], 0)
    r = finished(b, 105_000)[j.job_id]
    assert r.success and r.transfer_bytes == CHUNK
    assert (a[0].pool.written, a[0].pool.already_there) == (2, 1)


def test_the_capacity_and_the_eviction_order_are_the_pools():
    a, b = pool_of(capacity=2)
    store(a, ["x"], 0)
    store(b, ["y"], 0)
    assert hit(a, "y", 200_000) and hit(b, "x", 200_000)
    at(b, 200_000).touch(["x"], CTX)  # b's use keeps a's chunk
    store(a, ["z"], 300_000)
    assert hit(b, "z", 500_000) and hit(b, "x", 500_000) and not hit(a, "y", 500_000)


def test_a_store_that_lands_later_changes_nothing_before():
    """a's step began at 0 and its outputs land at 1 ms: until then b neither loses a chunk to it nor sees it."""
    a, b = pool_of(capacity=1)
    store(b, ["old"], 0)
    assert hit(b, "old", 200_000)
    store(a, ["new"], 200_000, lands=1_000_000)
    assert hit(b, "old", 999_999)
    assert not hit(b, "old", 1_000_000) and not hit(b, "new", 1_000_000)
    assert hit(b, "new", 1_105_000)


def test_a_chunk_being_read_by_one_engine_is_not_evicted_for_another():
    a, b = pool_of(capacity=1)
    store(a, ["x"], 0)
    load(b, ["x"], 200_000)
    j = store(a, ["y"], 250_000)
    assert not finished(a, 260_000)[j.job_id].success  # no room
    assert hit(a, "x", 400_000)


def test_the_pools_bandwidth_is_shared_and_each_link_is_its_own():
    alone = pool_of(engines=2, capacity=8)
    ends = [max(j.end_ns for j in e[0]._jobs) for e in alone if store(e, [str(id(e))], 0) and not at(e, 0).pool.advance(0)]
    assert ends == [105_000, 105_000]
    a, b = pool_of(engines=2, capacity=8, pool_gbps=5.0)  # a chunk holds the pool for 200 us
    store(a, ["x"], 0)
    store(b, ["y"], 0)
    a[0].pool.advance(0)
    assert [a[0]._jobs[0].end_ns, b[0]._jobs[0].end_ns] == [205_000, 405_000]


def test_an_engine_waits_for_the_pool_not_for_another_engines_link():
    """a's own link is booked for 8 chunks (105 us each) and the pool moves each in 25 us: b's chunk goes in the first gap."""
    a, b = pool_of(engines=2, capacity=16, pool_gbps=40.0)
    for i in range(8):
        store(a, [f"a{i}"], 0)
    store(b, ["b"], 0)
    a[0].pool.advance(0)
    assert [j.end_ns for j in a[0]._jobs] == [105_000 * (i + 1) for i in range(8)]
    assert b[0]._jobs[0].end_ns == 25_000 + 105_000


def test_the_pool_never_moves_more_than_its_bandwidth():
    engines = pool_of(engines=4, capacity=64, pool_gbps=20.0)  # half of the four links together; a chunk holds it for 50 us
    for i in range(40):
        store(engines[i * 7 % 4], [f"k{i}"], i * 3_000)
    engines[0][0].pool.advance(120_000)
    starts = sorted(j.start_ns for e in engines for j in e[0]._jobs)
    assert len(starts) == 40 and all(t - s >= 50_000 for s, t in zip(starts, starts[1:]))
    for e in engines:  # and an engine's own link one transfer at a time
        jobs = e[0]._jobs
        assert all(y.start_ns >= x.end_ns for x, y in zip(jobs, jobs[1:]))


# ---- whole runs -----------------------------------------------------------------

TIER = ["--kv-offload-gib", "0.3", "--kv-offload-tier", "cxl:2:30:250", "--router", "round-robin"]


def run(tmp_path, workload, name, *extra):
    out = tmp_path / f"{name}.csv"
    assert cli.main([*BASE, "--workload", str(workload), "--output", str(out), *TIER, *extra]) == 0
    return out


def cached(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N_SESSIONS * N_TURNS
    return sum(int(r["cached_tokens"]) for r in rows)


def test_a_session_whose_turns_change_engine_finds_its_kv_in_the_shared_pool(tmp_path, sessions):  # noqa: F811
    private = cached(run(tmp_path, sessions, "private", "--engines", "3"))
    shared = cached(run(tmp_path, sessions, "shared", "--engines", "3", "--kv-tier-shared-by", "3"))
    assert shared > 1.5 * private


@pytest.mark.parametrize("sched", ["--no-async-scheduling", "--async-scheduling"])
def test_workers_give_the_bytes_of_one_process(tmp_path, sessions, sched):  # noqa: F811
    pools = ["--engines", "6", "--kv-tier-shared-by", "2", "--kv-tier-pool-gbps", "1", sched]
    one = run(tmp_path, sessions, "one", *pools)
    for n in ("2", "3"):
        assert run(tmp_path, sessions, f"w{n}", *pools, "--workers", n).read_bytes() == one.read_bytes()


def test_engines_that_share_with_nobody_run_as_private_tiers_do(tmp_path, sessions):  # noqa: F811
    """Groups of 2 over one engine: a pool with one user is a private tier."""
    alone = run(tmp_path, sessions, "alone", "--engines", "1")
    pool = run(tmp_path, sessions, "pool", "--engines", "1", "--kv-tier-shared-by", "2")
    assert cached(pool) == cached(alone)


@pytest.mark.parametrize("args, message", [
    (["--kv-tier-shared-by", "2"], "needs --kv-offload-tier"),
    (["--kv-offload-gib", "1", "--kv-offload-tier", "cxl:2", "--kv-tier-pool-gbps", "5"], "needs --kv-tier-shared-by"),
    (["--kv-offload-gib", "1", "--kv-offload-tier", "cxl:2", "--kv-tier-shared-by", "0"], "must be positive"),
    (["--kv-offload-gib", "1", "--kv-offload-tier", "cxl:2", "--kv-tier-shared-by", "2", "--contention", "on"], "does not support"),
])
def test_bad_pool_flags_are_refused(sessions, capsys, args, message):  # noqa: F811
    assert cli.main([*BASE, "--workload", str(sessions), *args]) == 2
    assert message in capsys.readouterr().err
