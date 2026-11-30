"""A structured-output workload from an existing trace's prompts (ShareGPT-like token ids already on disk).

Each request keeps its source prompt and gets a constraint (JSON schema, regex or choice), drawn from a few shapes so
that some repeat (xgrammar's compile cache hits) and some are new (``--unique`` of the JSON ones carry a field name
no other request has: a compile miss each); ``--plain`` of the requests carry none. Arrivals are Poisson at ``--rate``.

    python scripts/gen_structured_workload.py --source sharegpt.jsonl --output structured.jsonl --num 200 --rate 2
"""

import argparse
import json
import random

PERSON = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
          "required": ["name", "age"]}
PRODUCT = {"type": "object", "properties": {
    "title": {"type": "string"}, "price": {"type": "number"},
    "category": {"enum": ["books", "toys", "tools", "food"]},
    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
    "required": ["title", "price", "category"]}
ORDER = {"type": "object", "properties": {
    "id": {"type": "integer"}, "customer": {"type": "object", "properties": {
        "name": {"type": "string"}, "email": {"type": "string"}, "vip": {"type": "boolean"}},
        "required": ["name", "email"]},
    "items": {"type": "array", "maxItems": 5, "items": {"type": "object", "properties": {
        "sku": {"type": "string"}, "qty": {"type": "integer", "minimum": 1}, "price": {"type": "number"},
        "notes": {"type": ["string", "null"]}}, "required": ["sku", "qty", "price"]}},
    "status": {"enum": ["new", "paid", "shipped", "returned"]}}, "required": ["id", "customer", "items", "status"]}
BIG = {"type": "object", "properties": {f"field_{i}": {"type": ["string", "integer", "boolean", "null"][i % 4]}
                                        for i in range(60)}, "required": [f"field_{i}" for i in range(0, 60, 7)]}
SHAPES = [{"json": PERSON}, {"json": PRODUCT}, {"json": ORDER}, {"json": BIG},
          {"regex": r"[a-z]{3,8}@[a-z]{3,8}\.(com|org|net)"}, {"choice": ["positive", "negative", "neutral"]}]
WEIGHTS = [4, 3, 2, 1, 2, 2]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="a trace with input_tok_ids (flat requests)")
    p.add_argument("--output", required=True)
    p.add_argument("--num", type=int, default=200)
    p.add_argument("--rate", type=float, default=2.0, help="requests per second")
    p.add_argument("--max-input", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=256, help="each call's max_tokens (output_toks)")
    p.add_argument("--unique", type=float, default=0.15, help="share of JSON requests with a never-seen schema")
    p.add_argument("--plain", type=float, default=0.2, help="share of requests with no constraint")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    src = [d for d in map(json.loads, open(a.source)) if d.get("input_tok_ids") and d["input_toks"] <= a.max_input]
    rng.shuffle(src)
    t = 0.0
    with open(a.output, "w") as f:
        for i, d in enumerate(src[:a.num]):
            t += rng.expovariate(a.rate)
            req = {"input_toks": d["input_toks"], "output_toks": a.max_tokens, "arrival_time_ns": int(t * 1e9),
                   "input_tok_ids": d["input_tok_ids"][:d["input_toks"]]}
            if rng.random() >= a.plain:
                shape = rng.choices(SHAPES, WEIGHTS)[0]
                if "json" in shape and rng.random() < a.unique:
                    schema = json.loads(json.dumps(shape["json"]))
                    schema["properties"][f"extra_{i}"] = {"type": "string"}
                    shape = {"json": schema}
                req["structured_outputs"] = shape
            f.write(json.dumps(req) + "\n")


if __name__ == "__main__":
    main()
