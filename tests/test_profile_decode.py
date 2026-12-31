"""augur.profile_decode: the grid, the random batches, and a fit that finds the weights its data were made with."""

import gzip
import json

import pytest

from augur.cost.tables import bundled_profile
from augur.profile_decode import counts, fit, kv_lengths, mixes, padded


def test_the_grid_and_the_padding():
    assert [padded(n) for n in (1, 3, 5, 8, 9, 130)] == [1, 4, 8, 8, 16, 136]
    assert counts(16) == list(range(1, 17)) and counts(128)[-1] == 128
    kv = kv_lengths(24574)
    assert kv[0] == 16 and kv[-1] == 24574 and 12288 in kv and kv == sorted(set(kv))


def test_random_batches_fit_the_cache_and_repeat():
    m = mixes(32, 8192, 40000)
    assert m == mixes(32, 8192, 40000) and {len(x) for x in m} == set(counts(32)) - {1}
    assert all(sum(x) <= 40000 and 16 <= min(x) and max(x) <= 8192 for x in m)


def test_fit_recovers_the_weights():
    p = json.loads(gzip.decompress(bundled_profile("RTX4060Ti", "Qwen/Qwen3-1.7B").read_bytes()))
    equal = lambda n, kv: 100_000 + 20 * n * kv
    grid = [[n, kv, equal(n, kv)] for n in (1, 2, 4, 8) for kv in (16, 1024, 4096, 16384, 24574)]

    def uneven(m):
        n, mean = len(m), sum(m) / len(m)
        e = equal(n, mean)
        return e + 0.2 * (equal(n, max(m)) - e) + 0.5 * (sum(sorted(m)[n // 2:]) - (n + 1) // 2 * mean) / (n * mean) * e
    data = {"grid": grid, "mix": [[m, uneven(m)] for m in mixes(8, 24574, 120000) if len(m) in (2, 4, 8)]}
    entry = fit(data, p)
    assert entry["counts"] == [1, 2, 4, 8]
    for w in entry["uneven"][2:]:
        assert w == pytest.approx([0.2, 0.5], abs=0.01)


def test_the_shipped_profile_is_what_its_shots_give():
    from augur.profile_shared import fit as shared_fit, read_shots
    path = bundled_profile("RTX4060Ti", "Qwen/Qwen3-1.7B")
    p = json.loads(gzip.decompress(path.read_bytes()))
    shots = json.loads(gzip.decompress((path.parent / "decode-shots" / "decode.json.gz").read_bytes()))
    assert fit(shots, p) == p["decode_attention"]
    shared = shared_fit(read_shots(path.parent / "shared-kv-shots" / f"{g}.csv" for g in ("main", "second", "third", "long")))
    assert {k: shared[k] for k in p["shared_kv"]} == p["shared_kv"]


def test_one_request_takes_the_times_measured_alone():
    p = json.loads(gzip.decompress(bundled_profile("RTX4060Ti", "Qwen/Qwen3-1.7B").read_bytes()))
    grid = [[n, kv, 300_000 + n * kv] for n in (1, 2) for kv in (16, 4096)]
    entry = fit({"grid": grid, "mix": [], "alone": [[16, 9000], [4096, 81000]]}, p)
    assert entry["ns"][0] == [[16, 4096], [9000, 81000]] and entry["ns"][1] == fit({"grid": grid, "mix": []}, p)["ns"][1]
