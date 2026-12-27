"""augur.profile_step: batches that fit the cache and stand alone, and the median difference per batch size and length."""

from collections import Counter

from augur.profile_step import ANSWER, batches, fit


def test_batches_fit_the_cache_and_arrive_together():
    rows = batches(64, 30_000)
    groups = Counter((r["arrival_time_ns"], r["input_toks"]) for r in rows)
    assert max(groups.values()) == 64 and all(n * (size + ANSWER) <= 30_000 for (_, size), n in groups.items())
    assert len({tuple(r["input_tok_ids"][:16]) for r in rows}) == len(rows)  # nothing for the prefix cache to share


def test_fit_takes_medians_and_never_adds_time():
    steps = [(4, 60.0, 1000 + (i % 3), 1201) for i in range(60)] + [(1, 60.0, 1000, 990)] * 60 + [(4, 450.0, 1000, 1500)] * 60
    steps += [(5, 60.0, 0, 9999)] * 60 + [(8, 60.0, 0, 9999)] * 3  # not a measured count; too few steps
    assert fit(steps) == {"kv": [82, 450], "counts": [[1, 4], [4]], "ns": [[0, -200], [-500]]}
