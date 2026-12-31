"""--engine-group: engines of different GPUs and settings in one cluster."""

import csv
import json

import pytest

from augur import cli

BASE = ["--model", "Qwen/Qwen3-1.7B", "--max-model-len", "8192", "--quiet"]
FIXED = ["--cost", "fixed", "--block-size", "16", "--num-gpu-blocks", "600", "--max-num-seqs", "16", "--max-num-batched-tokens", "512"]


def simulate(capsys, tmp_path, *args):
    out = tmp_path / "out.csv"
    assert cli.main([*args, "--output", str(out)]) == 0, capsys.readouterr().err
    text = capsys.readouterr().out
    with open(out) as f:
        return json.loads(text[text.rindex("\n{") + 1:] if "\n{" in text else text), out.read_bytes(), list(csv.DictReader(f))


def test_groups_like_the_run_change_nothing(capsys, tmp_path, workload):
    args = [*BASE, *FIXED, "--workload", workload]
    _, plain, _ = simulate(capsys, tmp_path, *args, "--engines", "3")
    s, split, _ = simulate(capsys, tmp_path, *args, "--engine-group", "1", "--engine-group", "2")
    assert split == plain
    assert [g["engines"] for g in s["engine_groups"]] == [1, 2]


def test_each_group_has_its_own_gpu_memory_and_batch_limits(capsys, tmp_path, workload):
    s, _, rows = simulate(capsys, tmp_path, *BASE, "--hardware", "RTX4060Ti", "--block-size", "16", "--num-gpu-blocks", "600", "--workload", workload,
                          "--router", "round-robin", "--engine-group", "1", "--engine-group", "2 --hardware H100 --cost roofline")
    small, big = s["engine_groups"]
    assert (small["hardware"], big["hardware"]) == ("RTX4060Ti", "H100")
    assert small["num_gpu_blocks"] == 600 < big["num_gpu_blocks"]  # the run's block count is the 4060 Ti's, not the H100's
    assert big["ttft_ms"]["mean"] < small["ttft_ms"]["mean"]
    assert small["calls"] + big["calls"] == len(rows) and small["calls"] == sum(r["instance id"] == "0" for r in rows)


def test_a_slower_group_takes_longer_steps(capsys, tmp_path, workload):
    s, _, rows = simulate(capsys, tmp_path, *BASE, *FIXED, "--workload", workload, "--router", "round-robin",
                          "--engine-group", "1 --fixed-step-ms 5", "--engine-group", "1 --fixed-step-ms 20")
    fast, slow = s["engine_groups"]
    assert slow["tpot_ms"]["p50"] > 2 * fast["tpot_ms"]["p50"]


def test_groups_fill_the_prefill_engines_first(capsys, tmp_path, workload):
    s, _, rows = simulate(capsys, tmp_path, *BASE, *FIXED, "--workload", workload, "--prefill-engines", "1",
                          "--decode-engines", "2", "--engine-group", "1 --fixed-step-ms 5",
                          "--engine-group", "2 --fixed-step-ms 20")
    assert {r["instance id"] for r in rows} == {"1", "2"}  # calls end on the decode engines
    assert s["engine_groups"][0]["calls"] == 0 and s["engine_groups"][0]["steps"] > 0


@pytest.mark.parametrize("group, why", [
    (["--hardware H100"], "starts with a number"),
    (["2 --router random"], "not a per-engine flag"),
    (["2 --hard H100"], "not a per-engine flag"),
    (["2 --hardware NoSuchGPU --cost fixed"], "no GPU memory size known"),
])
def test_bad_groups_say_why(capsys, workload, group, why):
    assert cli.main([*BASE, *FIXED, "--workload", workload, *sum((["--engine-group", g] for g in group), [])]) == 2
    assert why in capsys.readouterr().err


@pytest.mark.parametrize("flags, why", [
    (["--dp", "2"], "does not go with --dp"),
    (["--prefill-engines", "1", "--decode-engines", "1"], "add up to 3"),
])
def test_groups_must_fit_the_cluster(capsys, workload, flags, why):
    assert cli.main([*BASE, *FIXED, "--workload", workload, "--engine-group", "3", *flags]) == 2
    assert why in capsys.readouterr().err
