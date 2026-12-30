"""The vLLM Router's kv-aware policy (routes by the KV blocks each engine announces) and KV offload together
with prefill/decode (a MultiConnector of NIXL and the OffloadingConnector) and with data parallelism."""

import csv
import dataclasses
import heapq
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

import pytest
from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored

from augur.sim.coordinator import Coordinator
from augur.sim.engine import EngineSpec, SimEngine
from augur.sim.models import model_dir
from augur.sim.offload import OffloadLink
from augur.sim.router import KV_CREDITS, KvAware, _Policy, make_router
from augur.trace.workload import Call, Workload
from tests.test_pd_dp import MOE_CONFIG, MOE_MODEL, RoundCost

MODEL = "Qwen/Qwen3-1.7B"
BLOCK = 16
N_SESSIONS, N_TURNS = 10, 5


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    """Agent sessions whose turns grow by 160 tokens and wait 2 s for a tool: with 400 GPU blocks per engine
    a session's KV is usually evicted from the GPU before its next turn."""
    rng = random.Random(2)
    path = tmp_path_factory.mktemp("kvpd") / "sessions.jsonl"
    with open(path, "w") as f:
        for s in range(N_SESSIONS):
            prompt, subs = [rng.randrange(1000, 100_000) for _ in range(600)], []
            for _ in range(N_TURNS):
                out = [rng.randrange(1000, 100_000) for _ in range(40)]
                subs.append({"input_toks": len(prompt), "output_toks": len(out), "input_tok_ids": prompt,
                             "output_tok_ids": out, "tool_duration_ns": 2_000_000_000})
                prompt = prompt + out + [rng.randrange(1000, 100_000) for _ in range(120)]
            f.write(json.dumps({"session_id": f"s{s}", "arrival_time_ns": s * 50_000_000, "sub_requests": subs}) + "\n")
    return str(path)


# ---- kv-aware policy on hand-built engines and events ------------------------

class FakeEngine:
    """An engine whose block hashes are the prompt's block prefixes."""

    def __init__(self, engine_id, load=0):
        self.engine_id = engine_id
        self._load = load
        self.spec = SimpleNamespace(block_size=BLOCK)

    def load(self):
        return self._load

    def block_hasher(self, ids, earlier=None):
        return blocks_of(ids), None


def blocks_of(ids):
    return [hash(tuple(ids[:(i + 1) * BLOCK])) for i in range(len(ids) // BLOCK)]


ENGINES = [FakeEngine(i) for i in range(3)]


def call(cid, ids):
    return Call(call_id=cid, session_id=None, index=0, arrival_ns=0, prompt_ids=list(ids), output_toks=1,
                output_ids=[], tool_wait_ns=0)


def stored(ids, medium="GPU"):
    hashes = blocks_of(ids)
    return BlockStored(block_hashes=hashes, parent_block_hash=None, token_ids=[], block_size=BLOCK, lora_id=None,
                       medium=medium, lora_name=None)


def removed(ids, medium="GPU", keep=0):
    return BlockRemoved(block_hashes=blocks_of(ids)[keep:], medium=medium)


PROMPT = list(range(5000, 5000 + 40 * BLOCK))


def test_kv_aware_follows_the_engine_that_announced_the_prefix():
    r = make_router("kv-aware")
    r.observe(2, [stored(PROMPT)])
    assert r.route(call("a", PROMPT + [1, 2, 3]), ENGINES, 0) == 2


def test_kv_aware_falls_back_to_load_when_nothing_matches():
    r = make_router("kv-aware")
    engines = [FakeEngine(0, load=3), FakeEngine(1, load=1), FakeEngine(2, load=2)]
    assert r.route(call("a", range(100, 300)), engines, 0) == 1


def test_kv_aware_stops_following_after_blocks_are_removed_or_cleared():
    r = make_router("kv-aware")
    r.observe(1, [stored(PROMPT)])
    r.observe(1, [removed(PROMPT)])
    assert not r._credited_tokens(1, blocks_of(PROMPT), len(PROMPT), BLOCK)
    r.observe(2, [stored(PROMPT)])
    r.observe(2, [AllBlocksCleared()])
    assert not r._credited_tokens(2, blocks_of(PROMPT), len(PROMPT), BLOCK)
    first = r.route(call("a", PROMPT), ENGINES, 0)
    assert r.route(call("b", PROMPT), ENGINES, 0) != first  # nothing is held anywhere, so an idle engine is cheaper


def test_kv_aware_credits_one_slower_tier_not_a_run_joined_across_two():
    r = KvAware()
    h = blocks_of(PROMPT)
    r.observe(0, [stored(PROMPT[:10 * BLOCK], "GPU"), stored(PROMPT[:20 * BLOCK], "CPU"), stored(PROMPT, "STORAGE")])
    r.observe(0, [removed(PROMPT[:20 * BLOCK], keep=0, medium="STORAGE")])  # on storage only from block 20 on
    assert r._credited_tokens(0, h, len(PROMPT) + 1, BLOCK) == (10 + 10 * 0.8) * BLOCK


def test_kv_aware_counts_only_the_run_from_the_first_block():
    r = make_router("kv-aware")
    r.observe(0, [stored(PROMPT)])
    r.observe(0, [removed(PROMPT, keep=0)])
    r.observe(0, [stored(PROMPT)])
    r.observe(0, [removed(PROMPT[:BLOCK], keep=0)])  # block 0 gone: nothing is reusable from engine 0
    r.observe(1, [stored(PROMPT[:5 * BLOCK])])
    assert r.route(call("a", PROMPT), ENGINES, 0) == 1


def test_kv_aware_credits_cpu_blocks_at_four_fifths_of_gpu_blocks():
    r = make_router("kv-aware")
    r.observe(0, [stored(PROMPT[:20 * BLOCK], "CPU")])  # CPU-only prefix of 20 blocks
    r.observe(1, [stored(PROMPT[:20 * BLOCK], "GPU")])
    assert r.route(call("a", PROMPT), ENGINES, 0) == 1  # GPU beats CPU
    r2 = make_router("kv-aware")
    r2.observe(0, [stored(PROMPT[:20 * BLOCK], "CPU")])
    assert r2.route(call("a", PROMPT), ENGINES, 0) == 0  # CPU beats nothing
    # GPU holds 10 blocks, CPU continues to 40: (10 + 30 * 0.8) beats 20 on GPU alone
    r3 = make_router("kv-aware")
    r3.observe(0, [stored(PROMPT[:10 * BLOCK], "GPU"), stored(PROMPT, "CPU")])
    r3.observe(1, [stored(PROMPT[:20 * BLOCK], "GPU")])
    assert r3.route(call("a", PROMPT + [7]), ENGINES, 0) == 0


def test_kv_aware_never_credits_the_last_token():
    r = KvAware()
    r.observe(0, [stored(PROMPT)])
    h = blocks_of(PROMPT)
    assert r._credited_tokens(0, h, len(PROMPT), BLOCK) == len(PROMPT) - BLOCK  # a whole-block prompt: last block recomputed


def test_kv_aware_active_prefill_steers_a_burst_away_from_a_loaded_engine():
    r = make_router("kv-aware")
    r.observe(0, [stored(PROMPT)])
    first = r.route(call("a", PROMPT + [1]), ENGINES, 0)
    assert first == 0
    big = call("b", PROMPT + [2])
    # engine 0 holds the prefix but carries a request in flight: cost (new + active) * (batch + 1)
    engines = [FakeEngine(0, load=1), FakeEngine(1), FakeEngine(2)]
    r._count(0, 1000)  # (1 new + 1 active) * 1001 > 641 * 1
    assert r.route(big, engines, 0) in (1, 2)


class IndexPerEngine:
    """Which KV blocks one engine holds, per tier, from vLLM's KV events:
    BlockStored adds its block hashes to the tier named by its ``medium``
    (None or GPU: the GPU), BlockRemoved takes them out, AllBlocksCleared
    empties every tier. A hash is counted per announcement and gone when the
    removals match, as vLLM's docs ask consumers to do for the repeated
    announcements of the offload connector. Called by: KvAware."""

    def __init__(self) -> None:
        self.tiers: dict[str, Counter] = defaultdict(Counter)

    @staticmethod
    def _tier(medium) -> str:
        return "GPU" if medium is None else medium

    def apply(self, events) -> None:
        from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored
        for ev in events:
            if isinstance(ev, BlockStored):
                self.tiers[self._tier(ev.medium)].update(ev.block_hashes)
            elif isinstance(ev, BlockRemoved):
                held = self.tiers[self._tier(ev.medium)]
                for h in ev.block_hashes:
                    if held[h] > 1:
                        held[h] -= 1
                    else:
                        held.pop(h, None)
            elif isinstance(ev, AllBlocksCleared):
                self.tiers.clear()

    def count(self, medium: str) -> int:
        return len(self.tiers.get(medium, ()))


class SearchesEveryEngine(_Policy):
    """The kv-aware policy as the router's source reads: every engine is scored for every call."""

    def __init__(self, credits: dict | None = None, seed: int = 0) -> None:
        _Policy.__init__(self)
        self.rng = random.Random(seed)
        self.credits = dict(KV_CREDITS if credits is None else credits)
        self.index: dict[int, IndexPerEngine] = defaultdict(IndexPerEngine)
        self.active_prefill: dict[int, int] = defaultdict(int)
        self._prefill_of: dict[str, tuple[int, int]] = {}  # call id -> (engine, its new prefill tokens still counted)
        self._hashes: dict[str, list] = {}
        self.events_seen: dict[str, int] = defaultdict(int)  # BlockStored events by medium (diagnostic)

    def observe(self, engine_id: int, events) -> None:
        from vllm.distributed.kv_events import BlockStored
        for ev in events:
            if isinstance(ev, BlockStored):
                self.events_seen[self.index[engine_id]._tier(ev.medium)] += len(ev.block_hashes)
        self.index[engine_id].apply(events)

    def first_token(self, call, at_ns: int) -> None:
        held = self._prefill_of.get(call.call_id)
        if held is not None and held[1]:
            self.active_prefill[held[0]] -= held[1]
            self._prefill_of[call.call_id] = (held[0], 0)

    def _apply_releases(self, now_ns: int) -> None:
        due = []
        while self._releases and self._releases[0][0] <= now_ns:
            due.append(self._releases[0][2])
            heapq.heappop(self._releases)
        for cid in due:
            eid = self._engine_of.pop(cid, None)
            if eid is not None:
                self.in_flight[eid] -= 1
            held = self._prefill_of.pop(cid, None)
            if held is not None and held[1]:
                self.active_prefill[held[0]] -= held[1]
            self._hashes.pop(cid, None)

    def _block_hashes(self, call, engine) -> list:
        h = self._hashes.get(call.call_id)
        if h is None:
            hasher = getattr(engine, "block_hasher", None)
            h = self._hashes[call.call_id] = hasher(call.prompt_ids)[0] if hasher is not None else []
        return h

    def _credited_tokens(self, eid: int, hashes: list, n: int, block_size: int) -> float:
        held = self.index.get(eid)
        if held is None or not hashes:
            return 0.0
        cap = max(n - 1, 0) // block_size
        gpu = held.tiers.get("GPU", {})
        d = 0
        while d < len(hashes) and d < cap and hashes[d] in gpu:
            d += 1
        best = 0.0  # the slower tier whose own run past the GPU prefix is worth the most; runs are not joined across tiers
        for tier, credit in self.credits.items():
            blocks = held.tiers.get(tier)
            if tier == "GPU" or not blocks:
                continue
            i = d
            while i < len(hashes) and hashes[i] in blocks:
                i += 1
            best = max(best, (i - d) * credit)
        credited = (d + best) * block_size
        return min(credited, float(max(n - 1, 0)))

    def choose(self, call, engines, now_ns):
        n = len(call.prompt_ids)
        scored = []
        for e in engines:
            eid = e.engine_id
            bs = getattr(getattr(e, "spec", None), "block_size", 16)
            hashes = self._block_hashes(call, e)
            new = max(0, n - int(self._credited_tokens(eid, hashes, n, bs)))
            ptoken = new + self.active_prefill[eid]
            batch = max(self.in_flight[eid], e.load())
            scored.append((ptoken * (batch + 1), ptoken, batch, eid, new))
        zero = [s for s in scored if s[0] == 0]
        if zero:
            least = min(s[1:3] for s in zero)
            tied = [s for s in zero if s[1:3] == least]
        else:
            least = min(s[0] for s in scored)
            tied = [s for s in scored if s[0] == least]
        _, _, _, eid, new = self._pick_tied(tied)
        self.active_prefill[eid] += new
        self._prefill_of[call.call_id] = (eid, new)
        return eid


@pytest.mark.parametrize("seed", range(16))
def test_kv_aware_picks_what_scoring_every_engine_picks(seed):
    """Shared system prompts, growing sessions, blocks stored twice, removed from the middle, cleared, in slower tiers,
    engine ids with gaps and one the router never routes to, loads above the calls in flight, empty prompts."""
    rng = random.Random(seed)
    slower = ["CPU", "STORAGE"] if seed % 2 else []
    engines = [FakeEngine(3 * i + 1) for i in range(rng.choice([1, 5, 40, 90]))]
    fast, slow = make_router("kv-aware"), SearchesEveryEngine()
    tokens = lambda k: [rng.randrange(10_000) for _ in range(k)]  # noqa: E731
    systems = [tokens(k) for k in (0, 1, 5 * BLOCK, 20 * BLOCK)]
    sessions = [rng.choice(systems) + tokens(rng.randrange(4 * BLOCK)) for _ in range(20)]
    unanswered, unfinished = [], []
    for now in range(1, 700):
        s = rng.randrange(len(sessions))
        sessions[s] = (rng.choice(systems) if rng.random() < 0.1 else sessions[s]) + tokens(rng.randrange(2 * BLOCK))
        c = call(f"c{now}", [] if rng.random() < 0.01 else sessions[s])
        for e in engines:
            e._load = slow.in_flight[e.engine_id] + rng.choice([-1, 0, 0, 0, 0, 3])
        eid = fast.route(c, engines, now)
        assert eid == slow.route(c, engines, now), now
        unanswered.append(c), unfinished.append(c)
        events = [stored(c.prompt_ids, rng.choice([None, "GPU", *slower]))]
        old = rng.choice(sessions)
        if rng.random() < 0.4:
            events.append(removed(old, rng.choice(["GPU", *slower]), keep=rng.randrange(8)))
        if rng.random() < 0.02:
            events.append(AllBlocksCleared())
        where = rng.choice([eid, eid, eid, rng.choice(engines).engine_id, 1000])
        fast.observe(where, events), slow.observe(where, events)
        while unanswered and rng.random() < 0.5:
            done = unanswered.pop(rng.randrange(len(unanswered)))
            fast.first_token(done, now), slow.first_token(done, now)
        while unfinished and rng.random() < 0.48:
            done, at = unfinished.pop(rng.randrange(len(unfinished))), now + rng.randrange(5)
            fast.release(done, at), slow.release(done, at)
    assert fast.events_seen == slow.events_seen


def test_kv_aware_asks_only_engines_that_can_win_for_their_load():
    asked = []

    class Counts(FakeEngine):
        def load(self):
            asked.append(self.engine_id)
            return super().load()

    r, engines = make_router("kv-aware"), [Counts(i) for i in range(1000)]
    r.observe(7, [stored(PROMPT)])
    assert r.route(call("a", PROMPT + [1]), engines, 0) == 7
    assert asked == [7]


# ---- kv-aware on real engines: vLLM's own events -----------------------------

def spec_for(tmp_path, **kw):
    return EngineSpec(model_dir=model_dir("", MODEL, str(tmp_path), None), model_name=MODEL, kv_cache_bytes=1 << 30,
                      max_model_len=4096, max_num_batched_tokens=1024, max_num_seqs=16, block_size=16, num_gpu_blocks=400, **kw)


def run_cluster(tmp_path, workload, router, n=2, **kw):
    from augur.cost import FixedCost
    spec = spec_for(tmp_path, kv_events=(router == "kv-aware"), **kw)
    engines = [SimEngine(i, spec, FixedCost(base_ns=8_000_000)) for i in range(n)]
    r = make_router(router)
    rec = Coordinator(engines, r, Workload(workload, recorded_outputs=False)).run()
    return r, rec


def test_block_hashes_continued_from_an_earlier_prompt_are_those_of_the_whole_prompt(tmp_path):
    from augur.cost import FixedCost
    engine = SimEngine(0, spec_for(tmp_path, kv_events=True), FixedCost(base_ns=8_000_000))
    ids = list(range(5000, 5000 + 7 * BLOCK + 3))
    whole = engine.block_hasher(ids)[0]
    assert len(whole) == 7
    other = ids[:3 * BLOCK] + [1] + ids[3 * BLOCK + 1:]
    for before in (ids[:BLOCK - 1], ids[:2 * BLOCK], ids[:5 * BLOCK + 9], ids, other, ids + ids):  # the last two do not lead to it
        assert engine.block_hasher(ids, engine.block_hasher(before)[1])[0] == whole
    kept = None
    for n in (10, 40, 41, 90, len(ids)):  # turn by turn
        got, kept = engine.block_hasher(ids[:n], kept)
        assert got == whole[:n // BLOCK]


def test_kv_aware_keeps_a_session_on_the_engine_that_holds_its_blocks(tmp_path, sessions):
    _, rec = run_cluster(tmp_path, sessions, "kv-aware", n=4)
    where = {}
    for c in rec.done:
        where.setdefault(c.session_id, set()).add(c.instance_id)
    assert len(rec.done) == N_SESSIONS * N_TURNS
    assert all(len(v) == 1 for v in where.values())
    assert len({e for v in where.values() for e in v}) > 1  # and the sessions spread out


def test_kv_aware_hears_the_cpu_tier_when_offload_is_on(tmp_path, sessions):
    gpu_only, _ = run_cluster(tmp_path, sessions, "kv-aware", n=2)
    r, rec = run_cluster(tmp_path, sessions, "kv-aware", n=2, kv_offload_gib=1, kv_offload_link=OffloadLink(gbps=64))
    assert gpu_only.events_seen["GPU"] > 0 and not gpu_only.events_seen.get("CPU")
    assert r.events_seen["GPU"] > 0 and r.events_seen["CPU"] > 0
    assert len(rec.done) == N_SESSIONS * N_TURNS


def test_kv_aware_runs_repeat_exactly(tmp_path, sessions):
    runs = [[(c.call_id, c.instance_id, c.end_ns) for c in run_cluster(tmp_path, sessions, "kv-aware", n=3)[1].done]
            for _ in range(2)]
    assert runs[0] == runs[1]


# ---- KV offload with prefill/decode and with DP ------------------------------

PD = ["--model", MODEL, "--cost", "fixed", "--prefill-engines", "1", "--decode-engines", "1", "--block-size", "16", "--num-gpu-blocks", "400",
      "--max-num-seqs", "16", "--max-model-len", "4096", "--max-num-batched-tokens", "1024", "--fixed-step-ms", "8",
      "--fixed-per-token-us", "15", "--step-cpu-us", "0", "--quiet"]
SCHEDULING = {"sync": "--no-async-scheduling", "async": "--async-scheduling"}


def pd_rows(tmp_path, workload, name, *extra):
    out = tmp_path / f"{name}.csv"
    subprocess.run([sys.executable, "-m", "augur.cli", *PD, "--workload", workload, "--output", str(out), *extra],
                   check=True, env=dict(os.environ, VLLM_LOGGING_LEVEL="WARNING"),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(out) as f:
        return list(csv.DictReader(f))


def cached(rows):
    return sum(int(r["cached_tokens"]) for r in rows)


@pytest.mark.parametrize("mode", SCHEDULING)
def test_pd_with_offload_brings_evicted_turns_back_from_the_cpu_tier(tmp_path, sessions, mode):
    plain = pd_rows(tmp_path, sessions, "plain", SCHEDULING[mode])
    both = pd_rows(tmp_path, sessions, "both", SCHEDULING[mode], "--kv-offload-gib", "1")
    assert len(plain) == len(both) == N_SESSIONS * N_TURNS
    assert {r["instance id"] for r in both} == {"1"}  # still served by the decode engine
    assert cached(both) > 2 * cached(plain)


def test_pd_with_offload_runs_repeat_exactly(tmp_path, sessions):
    a = pd_rows(tmp_path, sessions, "a", "--kv-offload-gib", "1", "--async-scheduling")
    b = pd_rows(tmp_path, sessions, "b", "--kv-offload-gib", "1", "--async-scheduling")
    assert a == b


def test_pd_with_offload_and_tiers_runs(tmp_path, sessions):
    rows = pd_rows(tmp_path, sessions, "tier", "--kv-offload-gib", "0.25", "--kv-offload-tier", "cxl:1:64")
    assert len(rows) == N_SESSIONS * N_TURNS


def test_multi_connector_worker_report_is_logged(tmp_path):
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorWorkerMetadata
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingWorkerMetadata
    from vllm.v1.outputs import KVConnectorOutput

    from augur.verify.hooks import _kv_report
    inner = OffloadingWorkerMetadata()
    inner.mark_completed(7)
    out = SimpleNamespace(kv_connector_output=KVConnectorOutput(
        finished_recving={"r"}, kv_connector_worker_meta=MultiKVConnectorWorkerMetadata(metadata=(None, inner))))
    assert _kv_report(out) == {"jobs": [7], "recv": ["r"]}


def dp_run(tmp_path, workload, async_scheduling, offload):
    config = tmp_path / "moe.json"
    config.write_text(json.dumps(MOE_CONFIG))
    spec = EngineSpec(model_dir=model_dir("", MOE_MODEL, str(tmp_path), str(config)), model_name=MOE_MODEL,
                      kv_cache_bytes=1 << 30, max_model_len=4096, max_num_batched_tokens=1024, max_num_seqs=16,
                      block_size=16, num_gpu_blocks=300, async_scheduling=async_scheduling, data_parallel_size=2,
                      kv_offload_gib=1 if offload else None,
                      kv_offload_link=OffloadLink(gbps=64, latency_ns=20_000) if offload else None)
    cost = RoundCost(base_ns=8_000_000)
    engines = [SimEngine(i, dataclasses.replace(spec, data_parallel_rank=i), cost) for i in range(2)]
    coord = Coordinator(engines, make_router("round-robin"), Workload(workload, recorded_outputs=False))
    return coord, coord.run()


@pytest.mark.parametrize("mode", SCHEDULING)
def test_dp_with_offload_brings_evicted_turns_back_from_the_cpu_tier(tmp_path, sessions, mode):
    _, plain = dp_run(tmp_path, sessions, mode == "async", False)
    coord, both = dp_run(tmp_path, sessions, mode == "async", True)
    assert len(plain.done) == len(both.done) == N_SESSIONS * N_TURNS and coord.dp_rounds > 0
    assert sum(c.cached_tokens for c in both.done) > 1.5 * sum(c.cached_tokens for c in plain.done)


@pytest.mark.parametrize("mode", SCHEDULING)
def test_dp_with_offload_runs_repeat_exactly(tmp_path, sessions, mode):
    runs = [[(c.call_id, c.end_ns) for c in dp_run(tmp_path, sessions, mode == "async", True)[1].done]
            for _ in range(2)]
    assert runs[0] == runs[1]
