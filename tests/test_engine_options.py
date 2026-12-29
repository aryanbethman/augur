"""Options that change what an engine does or what a step costs, end to end through the CLI: --no-prefix-caching, --no-chunked-prefill, --enforce-eager,
--tp-link-bw, --tp-link-latency-ns, --roofline-params and --replay-arrivals."""

import csv
import glob
import json
from dataclasses import replace

import pytest

from augur.cli import main
from augur.cost.roofline import DEFAULT_PARAMS
from augur.verify.replay import compare, read_log, steps

RUN = ["--max-model-len", "4096", "--block-size", "16", "--num-gpu-blocks", "2000", "--max-num-seqs", "16", "--num-entries", "20",
       "--no-recorded-outputs", "--quiet"]
FIXED = ["--model", "Qwen/Qwen3-1.7B", "--cost", "fixed", "--fixed-step-ms", "8", "--fixed-per-token-us", "15"]
SMALL = ["--model", "Qwen/Qwen3-1.7B", "--hardware", "RTX4060Ti"]
TWO_GPUS = ["--model", "meta-llama/Llama-3.1-8B", "--hardware", "RTXPRO6000", "--tp", "2"]


@pytest.fixture
def simulate(capsys, tmp_path, workload):
    """Run augur on the shared workload; returns the summary, the mean latency in ns and the step log."""
    made = []

    def run(*args):
        name = tmp_path / f"run{len(made)}"
        made.append(name)
        assert main([*RUN, "--workload", workload, "--output", f"{name}.csv", "--step-log-vllm", str(name), *args]) == 0
        with open(f"{name}.csv") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 20
        text = capsys.readouterr().out
        (log,) = glob.glob(f"{name}.*.jsonl")
        return json.loads(text[text.index("{"):]), sum(float(r["latency"]) for r in rows) / len(rows), log
    return run


def test_without_prefix_caching_nothing_is_reused(simulate):
    assert simulate(*FIXED)[0]["prefix_hit_rate"] > 0  # a third of the requests share 256 tokens
    assert simulate(*FIXED, "--no-prefix-caching")[0]["prefix_hit_rate"] == 0


def split_prompts(log):
    """Requests whose first step does not compute their whole prompt."""
    events = read_log(log)
    prompt = {e["rid"]: e["prompt"] for e in events if e["ev"] == "add"}
    return [rid for s, _ in steps(events) for rid, hit in s["new"].items() if hit + s["tok"][rid] < prompt[rid]]


def test_without_chunked_prefill_no_prompt_is_split(simulate):
    budget = ["--max-num-batched-tokens", "4096", "--no-async-scheduling"]
    burst = ["--fixed-step-ms", "400"]  # slow steps, so that prompts queue up and do not all fit one step
    assert split_prompts(simulate(*FIXED, *budget, *burst)[2])
    assert not split_prompts(simulate(*FIXED, *budget, *burst, "--no-chunked-prefill")[2])


def test_eager_mode_pads_no_batch(simulate):
    assert simulate(*SMALL, "--enforce-eager")[1] < simulate(*SMALL)[1]


def test_a_slower_link_makes_a_two_gpu_engine_slower(simulate):
    default = simulate(*TWO_GPUS)[1]
    assert simulate(*TWO_GPUS, "--tp-link-bw", "4")[1] > default
    assert simulate(*TWO_GPUS, "--tp-link-latency-ns", "200000")[1] > default
    assert simulate(*TWO_GPUS, "--tp-link-bw", "16", "--tp-link-latency-ns", "20000")[1] == default


def test_roofline_parameters_come_from_the_file(simulate, tmp_path):
    def latency(params):
        path = tmp_path / "params.json"
        path.write_text(json.dumps(params.to_json()))
        return simulate(*SMALL, "--cost", "roofline", "--roofline-params", str(path))[1]
    default = simulate(*SMALL, "--cost", "roofline")[1]
    assert latency(DEFAULT_PARAMS) == default
    assert latency(replace(DEFAULT_PARAMS, attn_mem_eff=DEFAULT_PARAMS.attn_mem_eff / 2)) > default


def test_replayed_arrivals_with_the_same_prices_give_the_same_steps(simulate):
    log = simulate(*FIXED)[2]
    again = simulate(*FIXED, "--replay-arrivals", log)[2]
    result = compare(log, again)
    assert result["first_difference"] is None, result
