"""Workload.group_prefix_tokens / prefix_groups (--group-prefix-tokens, --prefix-groups): sessions that share a system prompt,
also between the copies of --replicate-sessions, whose own tokens are all different."""

import json

import pytest

from augur.trace.workload import Session, Workload


@pytest.fixture
def trace(tmp_path):
    def session(i, base):
        turns = [dict(input_toks=40 + 10 * t, output_toks=5, input_tok_ids=[base + j for j in range(40 + 10 * t)],
                      output_tok_ids=[base + 500 + j for j in range(5)], tool_duration_ns=0) for t in range(2)]
        return dict(session_id=f"s{i}", arrival_time_ns=i, sub_requests=turns)
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(session(i, 2000 * (i + 1))) + "\n" for i in range(6)))
    return str(path)


def prompts(path, **kw):
    """Session id -> the prompts of its turns."""
    w, out = Workload(path, **kw), {}
    for s in w.entries():
        assert isinstance(s, Session)
        out[s.session_id] = [w.next_call(s, 0).prompt_ids for _ in s.sub_requests]
    return out


def test_every_turn_starts_with_its_groups_prompt_and_keeps_its_own_tokens(trace):
    plain, grouped = prompts(trace, replicas=8), prompts(trace, replicas=8, group_prefix_tokens=64, prefix_groups=3)
    heads = set()
    for sid, turns in grouped.items():
        head = {tuple(p[:64]) for p in turns}
        assert len(head) == 1  # one group for the whole session
        heads |= head
        assert [list(p[64:]) for p in turns] == [list(p) for p in plain[sid]]
    assert len(heads) == 3


def test_groups_are_spread_evenly_and_the_same_in_every_run(trace):
    a = prompts(trace, replicas=100, group_prefix_tokens=16, prefix_groups=4)
    assert a == prompts(trace, replicas=100, group_prefix_tokens=16, prefix_groups=4)
    sizes = {}
    for turns in a.values():
        sizes[tuple(turns[0][:16])] = sizes.get(tuple(turns[0][:16]), 0) + 1
    assert len(sizes) == 4 and min(sizes.values()) > 0.7 * 150


def test_filler_prompts_and_flat_requests_get_it_too(tmp_path):
    path = tmp_path / "flat.jsonl"
    path.write_text("".join(json.dumps(dict(input_toks=30, output_toks=2, arrival_time_ns=i)) + "\n" for i in range(4)))
    for defer in (False, True):
        calls = list(Workload(str(path), filler_vocab=150000, defer_filler=defer, group_prefix_tokens=48).entries())
        assert {len(c.prompt_ids) for c in calls} == {78}
        assert len({tuple(list(c.prompt_ids)[:48]) for c in calls}) == 1 and len({tuple(c.prompt_ids) for c in calls}) == 4
        assert all(1000 <= t < 150000 for c in calls for t in c.prompt_ids)


def test_off_by_default_and_bad_values_refused(trace):
    assert prompts(trace) == prompts(trace, prefix_groups=5)
    for bad in (dict(group_prefix_tokens=-1), dict(group_prefix_tokens=8, prefix_groups=0)):
        with pytest.raises(ValueError):
            Workload(trace, **bad)
