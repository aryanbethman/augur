"""Workloads for a blind accuracy test: made from nothing augur was fitted on, so predict first, then run for real.

    python scripts/blind_workloads.py OUTDIR [--set 1|2] [--seed N]

chat_light / chat_heavy  lognormal prompts and answers, Poisson arrivals below / above what one RTX 4060 Ti serves
longdoc                  3,000-7,500-token prompts with short answers
multiturn                sessions of 3-8 turns whose prompts repeat the history, four system prompts, pauses between turns
Set 2 has other seeds and loads, and
bursts                   chat requests arriving 10 to 40 at once, quiet in between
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--set", type=int, default=1, choices=[1, 2])
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    made = [{"chat_light": (chat, 300, 2.0), "chat_heavy": (chat, 400, 4.5), "longdoc": (longdoc, 150, 0.8), "multiturn": (multiturn, 70, 0.6)},
            {"chat_mid": (chat, 400, 3.2), "longdoc_fast": (longdoc, 180, 1.1), "multiturn_busy": (multiturn, 110, 1.1),
             "bursts": (bursts, 400, 7.0)}][a.set - 1]
    seed = a.seed if a.seed is not None else (20261226, 777000)[a.set - 1]
    for i, (name, (f, n, rate)) in enumerate(made.items()):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as g:
            for row in f(random.Random(seed + i), n, rate):
                g.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
