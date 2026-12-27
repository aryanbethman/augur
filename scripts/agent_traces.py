"""Public agentic traces as augur workloads. Mooncake and Weka name a prompt's blocks by hash, so which prompts share which part
is real; the token ids are made up, one fixed run of ids per block name. LMCache's hold the text itself.

    python scripts/agent_traces.py mooncake toolagent_trace.jsonl OUT.jsonl [--num 400] [--stretch 5]
    python scripts/agent_traces.py weka traces.jsonl OUT.jsonl [--num 20] [--scale 8] [--rate 0.15]
    python scripts/agent_traces.py lmcache "train-00004-of-00005.parquet:3" OUT.jsonl --tokenizer tokenizer.json [--sessions gaia]

mooncake  Mooncake's FAST'25 traces (github.com/kvcache-ai/Mooncake, FAST25-release/traces, Apache-2.0): flat requests of a
          production service with 512-token blocks. ``--stretch`` slows the arrivals for a smaller cluster.
weka      Claude Code sessions, the corpus of SemiAnalysis's InferenceX AgentX benchmark (huggingface.co/datasets/semianalysisai/
          cc-traces-weka-062126, Apache-2.0), 64-token blocks named within a session. A call follows the one before after the
          recorded pause (at most ``--max-wait`` s). A subagent is a session of its own that starts when it was recorded to, not
          when its parent's call returns. ``--scale`` divides every length (contexts start near 64k tokens), keeping what is shared.
lmcache   Agent sessions with their text and tool times (huggingface.co/datasets/sammshen/lmcache-agentic-traces, CC-BY-4.0):
          OpenHands on SWE-bench, GAIA, WildClaw. Messages are written as ChatML and tokenized one by one, so that a call's
          prompt starts with the one before. ``TRACE`` is a parquet file or URL with row groups, FILE:G[,G...]; give several
          joined by spaces. ``--sessions`` picks by name (a regular expression), --num per file. Needs pyarrow, fsspec, tokenizers < 1.
Requests longer than --max-input tokens are left out, as are a session's calls from the first such one on.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import zlib


def block(name: str, size: int) -> list[int]:
    """The token ids of a block. Called by: prompt."""
    rng = random.Random(zlib.crc32(name.encode()))
    return [rng.randrange(1000, 150000) for _ in range(size)]


def prompt(scope: str, hash_ids: list[int], size: int, length: int, cache: dict) -> list[int]:
    """``length`` token ids of a prompt made of the named blocks; the last one may be cut. Called by: mooncake, _session."""
    out: list[int] = []
    for h in hash_ids:
        if (scope, h) not in cache:
            cache[scope, h] = block(f"{scope}/{h}", size)
        out += cache[scope, h]
    if len(out) < length:  # lengths rounded otherwise than the blocks
        out += block(f"{scope}/{hash_ids}/tail", length - len(out))
    return out[:length]


def mooncake(path: str, a) -> list[dict]:
    """Called by: main."""
    rows, cache, first = [], {}, None
    with open(path) as f:
        for d in map(json.loads, f):
            if d["input_length"] > a.max_input or d["output_length"] < 1:
                continue
            first = d["timestamp"] if first is None else first
            rows.append({"input_toks": d["input_length"], "output_toks": min(d["output_length"], a.max_output),
                         "arrival_time_ns": int((d["timestamp"] - first) * 1e6 * a.stretch) + 10**9,
                         "input_tok_ids": prompt("mooncake", d["hash_ids"], 512, d["input_length"], cache)})
            if len(rows) == a.num:
                break
    return rows


def _session(sid: str, scope: str, calls: list[dict], size: int, at_ns: int, a, cache: dict) -> dict | None:
    """Called by: weka."""
    subs = []
    for i, c in enumerate(calls[:a.max_calls]):
        n = c["in"] // a.scale
        if n > a.max_input:
            break
        nxt = calls[i + 1]["t"] if i + 1 < len(calls) else 0.0
        wait = min(max(nxt - c["t"] - (c.get("api_time") or 0.0), 0.0), a.max_wait)
        subs.append({"input_toks": n, "output_toks": min(max(1, c["out"] // a.scale), a.max_output),
                     "tool_duration_ns": int(wait * 1e9), "input_tok_ids": prompt(scope, c["hash_ids"], size, n, cache)})
    return {"session_id": sid, "arrival_time_ns": at_ns, "sub_requests": subs} if subs else None


def weka(path: str, a) -> list[dict]:
    """Called by: main."""
    rng, t, rows = random.Random(a.seed), 1.0, []
    with open(path) as f:
        for n, line in enumerate(f):
            if n == a.num:
                break
            d = json.loads(line)
            size, cache = d["block_size"] // a.scale, {}
            flat = [c for c in d["requests"] if c.get("type") != "subagent" and c["in"] // a.scale >= a.min_input]
            kept = _session(f"cc_{n}", d["id"], flat, size, int(t * 1e9), a, cache)
            if kept:
                rows.append(kept)
                span = flat[len(kept["sub_requests"]) - 1]["t"]
                for k, g in enumerate(c for c in d["requests"] if c.get("type") == "subagent"):
                    inner = [c for c in g.get("requests", []) if c.get("hash_ids")]
                    if inner and g["t"] <= span and (s := _session(f"cc_{n}_sub{k}", d["id"], inner, size,
                                                                   int((t + min(g["t"] - flat[0]["t"], 120.0)) * 1e9), a, cache)):
                        rows.append(s)
            t += rng.expovariate(a.rate)
    return sorted(rows, key=lambda r: r["arrival_time_ns"])


def lmcache(spec: str, a) -> list[dict]:
    """Called by: main."""
    import fsspec
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok, rng, picked = Tokenizer.from_file(a.tokenizer), random.Random(a.seed), []
    for part in spec.split():
        path, groups = part.rsplit(":", 1)
        table = pq.ParquetFile(fsspec.open(path, block_size=4 << 20).open())
        sessions: dict[str, dict] = {}
        for g in map(int, groups.split(",")):
            for batch in table.iter_batches(batch_size=16, row_groups=[g]):  # a call's row holds the whole conversation so far
                for r in batch.to_pylist():
                    s = sessions.setdefault(r["session_id"], {"calls": [], "messages": []})
                    s["calls"].append((len(r["input"]), r["output_length"], r["pre_gap"]))
                    s["messages"] = r["input"]
        whole = {k: v for k, v in sessions.items() if v["calls"][0][0] <= 3 and re.search(a.sessions, k)}  # not cut by the group's edge
        picked += [(k, whole[k]) for k in rng.sample(sorted(whole), min(a.num, len(whole)))]
    rng.shuffle(picked)
    t, rows = 1.0, []
    for sid, s in picked:
        ids, ends = [], []
        for m in s["messages"]:
            calls = "".join("\n<tool_call>\n" + json.dumps(c["function"]) + "\n</tool_call>" for c in m.get("tool_calls") or ())
            ids += tok.encode(f"<|im_start|>{m['role']}\n{m['content'] or ''}{calls}<|im_end|>\n", add_special_tokens=False).ids
            ends.append(len(ids))
        head = tok.encode("<|im_start|>assistant\n", add_special_tokens=False).ids
        subs = []
        for i, (n, out, _) in enumerate(s["calls"][:a.max_calls]):
            prompt_ids = ids[:ends[n - 1]] + head
            if len(prompt_ids) > a.max_input:
                break
            wait = s["calls"][i + 1][2] if i + 1 < len(s["calls"]) else 0.0
            subs.append({"input_toks": len(prompt_ids), "output_toks": min(max(1, out), a.max_output),
                         "tool_duration_ns": int(min(wait, a.max_wait) * 1e9), "input_tok_ids": prompt_ids})
        if subs:
            rows.append({"session_id": sid, "arrival_time_ns": int(t * 1e9), "sub_requests": subs})
            t += rng.expovariate(a.rate)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["mooncake", "weka", "lmcache"])
    p.add_argument("trace")
    p.add_argument("out")
    p.add_argument("--num", type=int, default=None, help="requests (mooncake, 400) or sessions (weka, 20; lmcache, 20 a file)")
    p.add_argument("--tokenizer", help="lmcache: the served model's tokenizer.json")
    p.add_argument("--sessions", default="", help="lmcache: only sessions whose name matches")
    p.add_argument("--stretch", type=float, default=5.0)
    p.add_argument("--scale", type=int, default=8)
    p.add_argument("--rate", type=float, default=0.15, help="weka: sessions a second")
    p.add_argument("--max-wait", type=float, default=10.0)
    p.add_argument("--max-calls", type=int, default=25)
    p.add_argument("--max-input", type=int, default=20000)
    p.add_argument("--min-input", type=int, default=1000, help="weka: leaves out the title and warm-up calls")
    p.add_argument("--max-output", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.num = a.num or (400 if a.kind == "mooncake" else 20)
    rows = {"mooncake": mooncake, "weka": weka, "lmcache": lmcache}[a.kind](a.trace, a)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    calls = [c for r in rows for c in r.get("sub_requests", [r])]
    print(f"{len(rows)} entries, {len(calls)} calls, mean input {sum(c['input_toks'] for c in calls) // len(calls)}, "
          f"output {sum(c['output_toks'] for c in calls) // len(calls)} tokens, longest {max(c['input_toks'] for c in calls)}")


if __name__ == "__main__":
    main()
