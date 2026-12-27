"""--growing-sessions: an agent trace that records only lengths still finds its earlier turns in the prefix cache."""

import json

import pytest

from augur.trace.workload import Workload

TURNS = [(100, 20), (180, 30), (150, 5)]


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "agents.jsonl"
    subs = [{"input_toks": i, "output_toks": o, "tool_duration_ns": 0} for i, o in TURNS]
    path.write_text("".join(json.dumps({"session_id": s, "arrival_time_ns": 0, "sub_requests": subs}) + "\n" for s in "ab"))
    return str(path)


def prompts(trace, **options):
    wl = Workload(trace, **options)
    return [[list(wl.next_call(s, 0).prompt_ids) for _ in TURNS] for s in wl.entries()]


@pytest.mark.parametrize("defer", [False, True])
def test_each_turn_starts_with_the_one_before(trace, defer):
    a, b = prompts(trace, filler_vocab=150_000, growing_sessions=True, defer_filler=defer)
    assert [len(p) for p in a] == [100, 180, 150]
    assert a[1][:100] == a[0] and a[1][:150] == a[2]
    assert a[0][:16] != b[0][:16]


def test_without_it_every_turn_is_new(trace):
    a, _ = prompts(trace, filler_vocab=150_000)
    assert a[1][:16] != a[0][:16]


def test_it_needs_ids_seeded_by_name(trace):
    with pytest.raises(ValueError, match="filler-vocab"):
        prompts(trace, growing_sessions=True)
