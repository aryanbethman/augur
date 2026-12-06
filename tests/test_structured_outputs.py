"""Structured outputs: augur runs vLLM's own xgrammar path (grammar compile, WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
bitmasks) and emits grammar-valid tokens; runs are deterministic, replay exactly, and unsupported settings are refused.

Needs Qwen3-1.7B's tokenizer in the local Hugging Face cache (skipped without it).
"""

import glob
import hashlib
import json
import os
import re
import subprocess
import sys

import pytest

from augur.sim.engine import _tokenizer_dir
from augur.sim.grammar import StructuredOutputsError
from augur.verify.replay import compare

BASE = ["--model", "Qwen/Qwen3-1.7B", "--cost", "fixed", "--num-gpu-blocks", "600", "--max-model-len", "8192",
        "--max-num-seqs", "16", "--max-num-batched-tokens", "512", "--fixed-step-ms", "8",
        "--fixed-per-token-us", "15", "--quiet"]
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}, "c": {"enum": ["a", "b"]}},
          "required": ["ok", "c"], "additionalProperties": False}
CONSTRAINTS = [{"choice": ["positive", "negative", "neutral"]}, {"regex": r"[a-z]{3,6}@[a-z]{3,6}\.(com|org)"},
               {"json": SCHEMA}, None]
STOP = {151645, 151643}  # Qwen3's <|im_end|> and <|endoftext|>


@pytest.fixture(scope="module")
def tokenizer():
    try:
        path = _tokenizer_dir("Qwen/Qwen3-1.7B")
    except StructuredOutputsError:
        pytest.skip("Qwen3-1.7B's tokenizer is not in the local Hugging Face cache")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


@pytest.fixture()
def wl(tmp_path):
    """Twelve calls of the four kinds (the last has no constraint), 40-token prompts, max_tokens 200."""
    path = tmp_path / "wl.jsonl"
    with open(path, "w") as f:
        for i in range(12):
            d = {"input_toks": 40, "output_toks": 200, "arrival_time_ns": i * 30_000_000,
                 "input_tok_ids": [1000 + 7 * i + j for j in range(40)]}
            if CONSTRAINTS[i % 4]:
                d["structured_outputs"] = CONSTRAINTS[i % 4]
            f.write(json.dumps(d) + "\n")
    return str(path)


def run(args, check=True):
    env = dict(os.environ, VLLM_LOGGING_LEVEL="WARNING", HF_HUB_OFFLINE="1")
    r = subprocess.run([sys.executable, "-m", "augur.cli", *BASE, *args], env=env, capture_output=True, text=True)
    if check:
        assert r.returncode == 0, r.stderr[-2000:]
    return r


def test_emitted_tokens_satisfy_the_grammar(wl, tokenizer, monkeypatch):
    from augur.cli import main
    from augur.sim.executor import SimWorker
    emitted: dict[str, list[int]] = {}
    sample = SimWorker.sample_structured

    def capture(self, out, grammar_output):
        rows = list(self._structured_rows)
        sample(self, out, grammar_output)
        for index, rid, _ in rows:
            emitted.setdefault(rid, []).append(out.sampled_token_ids[index][0])
    monkeypatch.setattr(SimWorker, "sample_structured", capture)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert main([*BASE, "--structured-outputs", "--workload", wl, "--no-async-scheduling"]) == 0
    checked = 0
    for i in range(12):
        toks = emitted.get(f"req_{i}")
        c = CONSTRAINTS[i % 4]
        if c is None:
            assert toks is None  # no grammar, no bitmask: emitted as before
            continue
        assert toks[-1] in STOP, (i, "the grammar did not complete within max_tokens")
        text = tokenizer.decode(toks[:-1])
        if "choice" in c:
            assert text in c["choice"], text
        elif "regex" in c:
            assert re.fullmatch(c["regex"], text), text
        else:
            doc = json.loads(text)
            assert isinstance(doc["ok"], bool) and doc["c"] in "ab" and set(doc) == {"ok", "c"}, text
        checked += 1
    assert checked == 9


@pytest.mark.parametrize("mode", ["--async-scheduling", "--no-async-scheduling"])
def test_rerun_is_byte_identical(tmp_path, wl, tokenizer, mode):
    out = []
    for n in range(2):
        run(["--structured-outputs", "--workload", wl, mode, "--grammar-compile-ms", "20",
             "--grammar-cache-hit-ms", "1", "--grammar-step-us", "30",
             "--output", str(tmp_path / f"{n}.csv"), "--step-log-vllm", str(tmp_path / f"s{n}")])
        (log,) = glob.glob(str(tmp_path / f"s{n}.*.jsonl"))
        out.append([hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (tmp_path / f"{n}.csv", log)])
    assert out[0] == out[1]


def test_compile_time_holds_the_request_back(tmp_path, tokenizer):
    wl = tmp_path / "one.jsonl"
    wl.write_text(json.dumps({"input_toks": 40, "output_toks": 8, "arrival_time_ns": 0,
                              "input_tok_ids": list(range(1000, 1040)),
                              "structured_outputs": {"choice": ["yes", "no"]}}) + "\n")
    ttft = []
    for ms in ("0", "250"):
        r = run(["--structured-outputs", "--workload", str(wl), "--grammar-compile-ms", ms, "--grammar-init-ms", "0"])
        ttft.append(json.loads(r.stdout[r.stdout.index("{"):])["ttft_ms"]["mean"])
    assert 245 < ttft[1] - ttft[0] < 255, ttft


@pytest.mark.parametrize("mode", ["--async-scheduling", "--no-async-scheduling"])
def test_replay_reproduces_every_step(tmp_path, wl, tokenizer, mode):
    flags = ["--structured-outputs", "--workload", wl, mode, "--grammar-compile-ms", "40",
             "--grammar-cache-hit-ms", "2"]
    run([*flags, "--step-log-vllm", str(tmp_path / "orig")])
    (orig,) = glob.glob(str(tmp_path / "orig.*.jsonl"))
    run([*flags, "--no-recorded-outputs", "--replay-durations", orig, "--step-log-vllm", str(tmp_path / "rep")])
    (rep,) = glob.glob(str(tmp_path / "rep.*.jsonl"))
    r = compare(orig, rep)
    assert r["steps_a"] > 20
    assert r["identical_steps"] == r["steps_a"] == r["steps_b"], r["at_first_difference"]


@pytest.mark.parametrize("flags, message", [
    (["--dp", "2"], "--dp"),
    (["--num-speculative-tokens", "3"], "speculative decoding"),
    (["--prefill-engines", "1", "--decode-engines", "1"], "prefill/decode"),
])
def test_unsupported_settings_are_refused(wl, flags, message):
    r = run(["--structured-outputs", "--workload", wl, *flags], check=False)
    assert r.returncode == 2 and f"does not support {message}" in r.stderr, r.stderr[-500:]


@pytest.fixture()
def sessions(tmp_path):
    """Six sessions of three turns, each turn under a constraint (a call that ends at its grammar's stop token ends well
    before its output_toks, which the workers' run-ahead must not assume)."""
    path = tmp_path / "sessions.jsonl"
    with open(path, "w") as f:
        for s in range(6):
            subs = [{"input_toks": 40, "output_toks": 200, "input_tok_ids": [1000 + 100 * s + 7 * t + j for j in range(40)],
                     "tool_duration_ns": 5_000_000 * t,
                     "structured_outputs": CONSTRAINTS[(s + t) % 3]} for t in range(3)]
            f.write(json.dumps({"session_id": f"s{s}", "arrival_time_ns": s * 20_000_000, "sub_requests": subs}) + "\n")
    return str(path)


@pytest.mark.parametrize("mode", ["--async-scheduling", "--no-async-scheduling"])
@pytest.mark.parametrize("kind, extra", [("wl", ["--router", "round-robin"]),
                                         ("sessions", ["--router", "sticky-least-loaded", "--delivery-latency-ms", "0.5"])])
def test_workers_match_one_process(tmp_path, request, tokenizer, kind, extra, mode):
    workload = request.getfixturevalue(kind)
    out = []
    for n in (1, 3):
        run(["--structured-outputs", "--workload", workload, mode, "--engines", "4", *extra, "--workers", str(n),
             "--grammar-compile-ms", "20", "--grammar-cache-hit-ms", "1", "--grammar-step-us", "30",
             "--output", str(tmp_path / f"{n}.csv"), "--step-log", str(tmp_path / f"{n}.steps.csv")])
        out.append([open(tmp_path / f"{n}{x}", "rb").read() for x in (".csv", ".steps.csv")])
    assert out[0] == out[1] and out[0][0].count(b"\n") > 12


def test_a_constraint_without_the_flag_is_refused(wl):
    r = run(["--workload", wl], check=False)
    assert r.returncode == 2 and "run with --structured-outputs" in r.stderr, r.stderr[-500:]
