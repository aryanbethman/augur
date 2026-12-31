"""Workloads for a blind accuracy test: made from nothing augur was fitted on, so predict first, then run for real.

    python scripts/blind_workloads.py OUTDIR [--set 1..7] [--seed N]

chat_light / chat_heavy  lognormal prompts and answers, Poisson arrivals below / above what one RTX 4060 Ti serves
longdoc                  3,000-7,500-token prompts with short answers
multiturn                sessions of 3-8 turns whose prompts repeat the history, four system prompts, pauses between turns
Set 2 has other seeds and loads, and
bursts                   chat requests arriving 10 to 40 at once, quiet in between
Set 3 has other seeds and loads again, and
agents                   coding-agent sessions: one of two long system prompts, 8-25 calls that append a tool's output each, short
                         waits, and now and then a compaction that keeps the system prompt and the newest part
docs_and_chat            long documents and chat requests side by side
Sets 4 to 7 are these kinds again with other seeds and loads (7: for Qwen3-4B, half as fast).
All fit --max-model-len 8192.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random


def chat(rng, n: int, rate: float) -> list[dict]:
    """Flat requests of chat-like lengths. Called by: main."""
    t, rows = 1.0, []
    for _ in range(n):
        rows.append({"input_toks": min(4096, max(16, int(rng.lognormvariate(math.log(350), 1.0)))),
                     "output_toks": min(1200, max(8, int(rng.lognormvariate(math.log(220), 0.8)))),
                     "arrival_time_ns": int(t * 1e9)})
        t += rng.expovariate(rate)
    return rows


def bursts(rng, n: int, gap_s: float) -> list[dict]:
    """Chat requests in bursts of 10 to 40 within half a second, ``gap_s`` apart on average. Called by: main."""
    rows, t = chat(rng, n, 1.0), 1.0
    i = 0
    while i < n:
        size = rng.randint(10, 40)
        for row, at in zip(rows[i:i + size], sorted(rng.random() * 0.5 for _ in range(size))):
            row["arrival_time_ns"] = int((t + at) * 1e9)
        i, t = i + size, t + 0.5 + rng.expovariate(1 / gap_s)
    return rows


def longdoc(rng, n: int, rate: float) -> list[dict]:
    """Long prompts, short answers. Called by: main."""
    t, rows = 1.0, []
    for _ in range(n):
        rows.append({"input_toks": rng.randint(3000, 7500), "output_toks": rng.randint(60, 300), "arrival_time_ns": int(t * 1e9)})
        t += rng.expovariate(rate)
    return rows


def multiturn(rng, n: int, rate: float) -> list[dict]:
    """Sessions whose every prompt is the previous one, an answer and a new question. Called by: main."""
    ids = lambda k: [rng.randrange(1000, 150000) for _ in range(k)]
    systems, t, rows = [ids(rng.randint(400, 1200)) for _ in range(4)], 1.0, []
    for s in range(n):
        prompt, turns = list(rng.choice(systems)), []
        for _ in range(rng.randint(3, 8)):
            prompt = prompt + ids(rng.randint(30, 500))
            out = rng.randint(50, 400)
            if len(prompt) + out > 8000:
                break
            turns.append({"input_toks": len(prompt), "output_toks": out, "input_tok_ids": prompt,
                          "tool_duration_ns": int(min(20.0, rng.lognormvariate(math.log(3), 0.7)) * 1e9)})
            prompt = prompt + ids(out)
        rows.append({"session_id": f"chat_{s}", "arrival_time_ns": int(t * 1e9), "sub_requests": turns})
        t += rng.expovariate(rate)
    return rows


def agents(rng, n: int, rate: float) -> list[dict]:
    """Coding-agent sessions (see the module docstring). Called by: main."""
    ids = lambda k: [rng.randrange(1000, 150000) for _ in range(k)]
    systems, t, rows = [ids(k) for k in (1800, 2600)], 1.0, []
    for s in range(n):
        system = rng.choice(systems)
        prompt, calls = system + ids(rng.randint(80, 600)), []
        for _ in range(rng.randint(8, 25)):
            out = min(700, max(20, int(rng.lognormvariate(math.log(90), 0.7))))
            if len(prompt) + out > 7900:
                prompt = system + prompt[-rng.randint(800, 2000):]
            calls.append({"input_toks": len(prompt), "output_toks": out, "input_tok_ids": prompt,
                          "tool_duration_ns": int(min(15.0, rng.lognormvariate(math.log(0.6), 1.0)) * 1e9)})
            prompt = prompt + ids(out + min(2500, max(15, int(rng.lognormvariate(math.log(250), 1.0)))))
            prompt = prompt[:7900 - 700]
        rows.append({"session_id": f"agent_{s}", "arrival_time_ns": int(t * 1e9), "sub_requests": calls})
        t += rng.expovariate(rate)
    return rows


def docs_and_chat(rng, n: int, rate: float) -> list[dict]:
    """A third long documents, the rest chat, in one Poisson stream. Called by: main."""
    docs, talk, t, rows = longdoc(rng, n, 1.0), chat(rng, n, 1.0), 1.0, []
    for d, c in zip(docs, talk):
        rows.append({**(d if rng.random() < 1 / 3 else c), "arrival_time_ns": int(t * 1e9)})
        t += rng.expovariate(rate)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--set", type=int, default=1, choices=[1, 2, 3, 4, 5, 6, 7])
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    made = [{"chat_light": (chat, 300, 2.0), "chat_heavy": (chat, 400, 4.5), "longdoc": (longdoc, 150, 0.8), "multiturn": (multiturn, 70, 0.6)},
            {"chat_mid": (chat, 400, 3.2), "longdoc_fast": (longdoc, 180, 1.1), "multiturn_busy": (multiturn, 110, 1.1),
             "bursts": (bursts, 400, 7.0)},
            {"agents": (agents, 45, 0.35), "docs_and_chat": (docs_and_chat, 300, 2.0), "surge": (chat, 420, 6.0),
             "bursts_close": (bursts, 400, 4.5)},
            {"agents_busy": (agents, 45, 0.5), "docs_and_chat_busy": (docs_and_chat, 280, 2.3), "surge_long": (chat, 480, 5.3),
             "longdoc_mid": (longdoc, 160, 0.95)},
            {"chat_busy": (chat, 420, 4.0), "longdoc_busy": (longdoc, 150, 1.05)},
            {"chat_steady": (chat, 420, 4.3), "multiturn_mid": (multiturn, 95, 0.85), "bursts_mid": (bursts, 380, 5.5)},
            {"chat_4b": (chat, 260, 1.7), "docs_and_chat_4b": (docs_and_chat, 170, 0.9), "multiturn_4b": (multiturn, 55, 0.4),
             "agents_4b": (agents, 20, 0.16)}][a.set - 1]
    seed = a.seed if a.seed is not None else (20261226, 777000, 31337000, 4242000, 5555000, 6789000, 7447000)[a.set - 1]
    for i, (name, (f, n, rate)) in enumerate(made.items()):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as g:
            for row in f(random.Random(seed + i), n, rate):
                g.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
