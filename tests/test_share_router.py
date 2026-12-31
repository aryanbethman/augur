"""The sharing-aware router (augur.sim.share_router): its step line, its bookkeeping, and choices on hand-built calls."""

import random
from pathlib import Path

import pytest

from augur.cost import SeqWork, StepShape
from augur.cost.tables import TableCost
from augur.sim.router import make_router
from augur.sim.share_router import CHUNK, StepLine, fit_step
from augur.trace.workload import Call

PROFILE = Path(__file__).parents[1] / "augur/profiles/RTX4060Ti/Qwen--Qwen3-1.7B/bf16-tp1.json.gz"
# 1 ms a step, 0.1 ms a call, 0.4 us a distinct KV token, 0.1 us a shared one, 0.1 ms a prefill token
LINE = StepLine(1e6, 1e5, 400.0, 100.0, 1e5)


class Engine:
    def __init__(self, engine_id):
        self.engine_id = engine_id

    def load(self):
        raise AssertionError("the router counts for itself")


TWO = [Engine(0), Engine(1)]


def call(cid, ids, out=100):
    return Call(call_id=cid, session_id=None, index=0, arrival_ns=0, prompt_ids=list(ids), output_toks=out,
                output_ids=[], tool_wait_ns=0)


def router(line=LINE, kv_tokens=10**6, **kw):
    return make_router("sharing-aware", step_line=line, kv_tokens=kv_tokens, **kw)


def test_calls_with_a_common_prompt_go_together_and_others_apart():
    r = router()
    a, b = range(8192), range(10**6, 10**6 + 8192)
    assert r.route(call("a0", a), TWO, 0) == 0
    assert r.route(call("b0", b), TWO, 0) == 1
    assert r.route(call("a1", a), TWO, 0) == 0
    assert r.route(call("b1", b), TWO, 0) == 1


def test_only_the_shared_term_keeps_sharers_together_when_prefill_is_free():
    free = LINE._replace(per_prefill=0.0, per_call=0.0)
    a, b = range(8192), range(10**6, 10**6 + 4096)
    for decode, want in (("shared", 0), ("unshared", 1)):
        r = router(free, decode=decode)
        assert r.route(call("a0", a), TWO, 0) == 0
        assert r.route(call("b0", b), TWO, 0) == 1
        assert r.route(call("a1", a), TWO, 0) == want  # beside a0, or beside the shorter b0


def test_a_popular_prompt_spills_over_once_the_queue_costs_more_than_a_second_copy():
    r = router()
    where = []
    for i in range(64):
        c = call(f"c{i}", list(range(2048)) + [i])
        where.append(r.route(c, TWO, i))
        r.first_token(c, i)
    assert where[:2] == [0, 0] and 1 in where


def test_a_full_cache_sends_the_call_elsewhere():
    prompt = [list(range(k * 10**6, k * 10**6 + 4096)) for k in range(3)]
    free = StepLine(1e6, 0.0, 0.0, 0.0, 0.0)
    r = router(free, kv_tokens=6000)
    assert [r.route(call(str(k), prompt[k]), TWO, 0) for k in range(2)] == [0, 1]
    assert router(free, kv_tokens=10**6).route(call("x", prompt[2]), TWO, 0) == 0


def test_the_books_balance_after_every_call_has_ended():
    rng, r, live = random.Random(3), router(max_tree_size=64 * CHUNK * 8), []
    heads = [[rng.randrange(10**5) for _ in range(1000)] for _ in range(4)]
    for i in range(300):
        c = call(f"c{i}", rng.choice(heads)[:rng.randrange(1, 1000)] + [i] * rng.randrange(300), out=rng.randrange(1, 50))
        r.route(c, TWO, i)
        live.append(c)
        if rng.random() < 0.7:
            r.first_token(rng.choice(live), i)
        while len(live) > 12:
            r.release(live.pop(rng.randrange(len(live))), i)
        for e in r.state.values():
            assert len(e.sent) <= 64 and e.distinct <= e.kv
    outputs = r._outputs + sum(v[3] for v in r._calls.values())
    for c in live:
        r.release(c, 300)
    r._apply_releases(300)
    assert not any(r.in_flight.values()) and not r._calls and not r._prefill_of
    assert all(e.kv == e.prefill == e.distinct == 0 for e in r.state.values())
    assert r._finished == 300 and r._outputs == outputs + sum(c.output_toks for c in live)


def test_a_prompt_is_forgotten_from_its_end():
    r = router(max_tree_size=20 * CHUNK * 8)
    r.route(call("a", range(16 * CHUNK)), TWO[:1], 0)
    r.route(call("b", range(10**6, 10**6 + 12 * CHUNK)), TWO[:1], 0)
    from augur.sim.share_router import _chunks, _leading
    assert _leading(_chunks(list(range(16 * CHUNK))), r.state[0].sent) == 8


def test_the_step_line_follows_the_profile():
    cost = TableCost(PROFILE)
    line = fit_step(cost, 87_680)
    errors = []
    for n, kv, common in ((1, 6000, 0), (4, 6000, 0), (8, 9000, 8192), (12, 5000, 0), (16, 9000, 8192), (24, 3000, 2048), (3, 20000, 16384)):
        real = cost.step_ns(StepShape(tuple(SeqWork(1, kv, True, shared_kv=common if i else 0) for i in range(n))))
        errors.append(line.decode_ns(n, n * kv - (n - 1) * common, (n - 1) * common) / real - 1)
    print(line, [f"{e:+.1%}" for e in errors])
    assert max(map(abs, errors)) < 0.15 and 0 < line.per_shared < line.per_kv


def test_it_needs_the_line_and_the_cache_size():
    with pytest.raises(ValueError):
        make_router("sharing-aware")
