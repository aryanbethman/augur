"""Cluster routers: pick an engine for each released call.

Placement is outside vLLM. ``round-robin`` and ``least-loaded`` are augur's
simple policies (least-loaded matches LLMServingSim's default router). The
others port the vLLM Router's policies (github.com/vllm-project/router,
src/policies, main as of 2026-11-18; cache-aware and kv-aware checked against the source of release 0.1.18.1)
with its CLI defaults:

* ``random``: uniform over the engines.
* ``power-of-two``: two distinct engines drawn at random; the one with fewer
  requests in flight wins, ties to the first drawn.
* ``cache-aware`` (the router's default): a prefix tree per engine of the
  prompts sent to it, keyed on token ids as the router does in its normal
  mode. Unless in-flight counts are imbalanced, the engines with the best
  match go first when that match is above ``cache_threshold``; among the
  candidates the fewest in flight wins, ties at random. Every
  ``eviction_interval_s`` each tree drops its least recently used prompts
  until it is within ``max_tree_size``.
* ``consistent-hash``: a ring with 160 virtual nodes per engine.
* ``rendezvous-hash``: the highest hash of (key, engine) wins.
* ``kv-aware``: routes by which engine holds the prompt's KV blocks (see ``KvAware``).
* ``sticky-least-loaded``: a session keeps the engine it was first given
  (the one with the fewest sessions then) until it is idle past its expiry.

``sharing-aware`` is augur's own and no vLLM Router policy (augur/sim/share_router.py).

The hash policies key a call on its session id (the router reads the
``x-session-id`` header) or, without one, on its prompt. "In flight" is the
router's own count: from routing until the response stream ends
(``release``). Not ported: the router's hash function (FurcHash over
MurmurHash64A; engine URLs are synthetic here, so any good 64-bit hash
places keys alike) and health checks and circuit breakers (every engine is
healthy). The kv-aware policy ports the router's scoring (kv_aware.rs); what it
assumes is listed on ``KvAware``.
"""

from __future__ import annotations

import bisect
import hashlib
import heapq
import inspect
import random
from array import array
from collections import Counter, defaultdict
from typing import Protocol, Sequence

import numpy as np

S = 1_000_000_000  # ns per second
TOKEN_WIDTH = 8  # the router writes a token id as 8 hex characters; max_tree_size counts characters
VIRTUAL_NODES = 160
SWEEP_NS = 60 * S  # sticky-least-loaded drops expired sessions at most this often


class EngineView(Protocol):
    engine_id: int

    def load(self) -> int: ...


class Router(Protocol):
    def route(self, call, engines: Sequence[EngineView], now_ns: int) -> int: ...

    def release(self, call, at_ns: int = 0) -> None: ...


class _Policy:
    """Counts each engine's requests in flight as the vLLM Router does, from
    routing until the response stream ends. Called by: Coordinator._pick
    (route), Coordinator._finish and _on_step_done (release). Calls: choose."""

    # What choose reads beyond its own state, for --workers (augur.sim.parallel): "none", completions known up to
    # the call's arrival ("completions": in-flight counts), the engines' number of unfinished requests ("load"), or
    # the engines' own state at that instant ("engines").
    needs = "none"

    def __init__(self) -> None:
        self.in_flight: dict[int, int] = defaultdict(int)
        self._engine_of: dict[str, int] = {}
        self._releases: list[tuple[int, int, str]] = []  # (at_ns, order, call id)
        self._order = 0

    def _pick_tied(self, tied: Sequence[int]) -> int:
        """One of the equally good ones at random, as the router does (pick_tied). Called by: CacheAware, KvAware."""
        return tied[0] if len(tied) == 1 else tied[self.rng.randrange(len(tied))]

    def route(self, call, engines: Sequence[EngineView], now_ns: int) -> int:
        self._apply_releases(now_ns)
        eid = self.choose(call, engines, now_ns)
        self._count(eid, 1)
        self._engine_of[call.call_id] = eid
        return eid

    def _count(self, eid: int, by: int) -> None:
        """A request goes to the engine (1) or leaves it (-1). Called by: route, _apply_releases."""
        self.in_flight[eid] += by

    def release(self, call, at_ns: int = 0) -> None:
        """The call's response stream ends at at_ns. Applied at the first
        routing decision at or after it, so the coordinator needs no event
        of its own for it."""
        self._order += 1
        heapq.heappush(self._releases, (at_ns, self._order, call.call_id))

    def _apply_releases(self, now_ns: int) -> None:
        while self._releases and self._releases[0][0] <= now_ns:
            _, _, cid = heapq.heappop(self._releases)
            eid = self._engine_of.pop(cid, None)
            if eid is not None:
                self._count(eid, -1)

    def choose(self, call, engines: Sequence[EngineView], now_ns: int) -> int:
        raise NotImplementedError


class RoundRobin(_Policy):
    def __init__(self) -> None:
        super().__init__()
        self._next = 0

    def choose(self, call, engines, now_ns):
        i = self._next % len(engines)
        self._next += 1
        return engines[i].engine_id


class LeastLoaded(_Policy):
    """Fewest waiting + running requests in the engine; ties go to the lowest
    engine id. Matches the fork's default router, which counts requests only."""

    needs = "load"

    def choose(self, call, engines, now_ns):
        return min(engines, key=lambda e: (e.load(), e.engine_id)).engine_id


class RandomChoice(_Policy):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.rng = random.Random(seed)

    def choose(self, call, engines, now_ns):
        return engines[self.rng.randrange(len(engines))].engine_id


class PowerOfTwo(_Policy):
    needs = "completions"

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.rng = random.Random(seed)

    def choose(self, call, engines, now_ns):
        if len(engines) == 1:
            return engines[0].engine_id
        i = self.rng.randrange(len(engines))
        j = self.rng.randrange(len(engines))
        while j == i:
            j = self.rng.randrange(len(engines))
        a, b = engines[i].engine_id, engines[j].engine_id
        return a if self.in_flight[a] <= self.in_flight[b] else b


class CacheAware(_Policy):
    """The vLLM Router's cache_aware policy, normal (token id) path. The router matches a prompt against every
    engine's tree; here only against the engines that can hold it (``_best_match``), with the same choice, so that a
    call costs about the same on 16 engines as on 16,384. Calls: PrefixTree."""

    needs = "completions"

    def __init__(self, cache_threshold: float = 0.3, balance_abs_threshold: int = 64,
                 balance_rel_threshold: float = 1.5, eviction_interval_s: float = 120.0,
                 max_tree_size: int = 1 << 25, seed: int = 0) -> None:
        super().__init__()
        self.rng = random.Random(seed)
        self.cache_threshold = cache_threshold
        self.balance_abs_threshold = balance_abs_threshold
        self.balance_rel_threshold = balance_rel_threshold
        self.eviction_ns = int(eviction_interval_s * S)
        self.max_tree_tokens = max_tree_size // TOKEN_WIDTH
        self.trees: dict[int, PrefixTree] = defaultdict(PrefixTree)
        self._next_eviction = self.eviction_ns
        self._holders: dict[int, set[int]] = {}  # _mark of a prompt's start -> positions of engines sent such a one
        self._position: dict[int, int] = {}  # engine id -> its place among the engines
        self._loads = np.zeros(0, np.int64)  # in_flight, by position

    def _count(self, eid: int, by: int) -> None:
        super()._count(eid, by)
        i = self._position.get(eid)
        if i is not None:
            self._loads[i] += by

    def choose(self, call, engines, now_ns):
        self._evict_due(now_ns)
        if not self._position:
            self._position = {e.engine_id: i for i, e in enumerate(engines)}
            self._loads = np.zeros(len(engines), np.int64)
        elif len(engines) != len(self._position):
            raise ValueError("cache-aware routing needs the same engines for every call")
        key = PrefixTree.key(call.prompt_ids)
        loads = self._loads
        lo, hi = int(loads.min()), int(loads.max())
        imbalanced = hi - lo > self.balance_abs_threshold and hi > lo * self.balance_rel_threshold
        matched = [] if imbalanced else self._best_match(key, engines)
        if matched:
            least = min(loads[i] for i in matched)
            tied = sorted(i for i in matched if loads[i] == least)
        else:
            tied = np.flatnonzero(loads == lo)
        pick = int(self._pick_tied(tied))
        eid = engines[pick].engine_id
        self.trees[eid].insert(key, now_ns)
        self._note(key, pick)
        return eid

    def _best_match(self, key: bytes, engines) -> list[int]:
        """Positions of the engines whose tree matches the most of key; none if that is not above cache_threshold.
        An engine that matches m tokens was sent a prompt with the same start, so it is among the holders of key's
        mark at every marked length up to m: from the longest length down, the first at which a holder really matches that
        much has all the best ones. Holders are never removed (evicted prompts, equal marks), hence the search."""
        n = len(key) // 8
        found: dict[int, int] = {}
        for length in reversed(_mark_lengths(n)):
            for i in self._holders.get(_mark(key, length), ()):
                if i not in found:
                    found[i] = self.trees[engines[i].engine_id].match(key)
            best = max(found.values(), default=0)
            if best >= length:
                return [i for i, m in found.items() if m == best] if best / n > self.cache_threshold else []
            if length / n <= self.cache_threshold:
                return []  # whatever is left matches less than this
        return []

    def _note(self, key: bytes, position: int) -> None:
        """The engine at this position holds key: file it under every mark of key."""
        for length in _mark_lengths(len(key) // 8):
            self._holders.setdefault(_mark(key, length), set()).add(position)

    def _evict_due(self, now_ns: int) -> None:
        """The router evicts on a timer from its start. Passes that fell
        between two routing decisions collapse into one: with no insert in
        between, a second pass changes nothing."""
        if self.eviction_ns <= 0 or now_ns < self._next_eviction:
            return
        for tree in self.trees.values():
            tree.evict(self.max_tree_tokens)
        self._next_eviction = (now_ns // self.eviction_ns + 1) * self.eviction_ns


class _Node:
    __slots__ = ("label", "children", "parent", "stamp")

    def __init__(self, label: bytes, parent: "_Node | None", stamp: int):
        self.label = label
        self.children: dict[bytes, _Node] = {}
        self.parent = parent
        self.stamp = stamp


class PrefixTree:
    """One engine's prompts as a radix tree over token ids (8 bytes each).
    Each node holds when a prompt last went through it, for LRU eviction of
    leaves as in the router's tree. Called by: CacheAware."""

    def __init__(self) -> None:
        self.root = _Node(b"", None, 0)
        self.size = 0  # tokens held

    @staticmethod
    def key(token_ids) -> bytes:
        return array("Q", token_ids).tobytes()

    def match(self, key: bytes) -> int:
        """Tokens of key that a prompt in the tree starts with."""
        node, pos = self.root, 0
        while pos < len(key):
            child = node.children.get(key[pos:pos + 8])
            if child is None:
                break
            k = _common_prefix(child.label, key, pos)
            pos += k
            if k < len(child.label):
                break
            node = child
        return pos // 8

    def insert(self, key: bytes, stamp: int) -> None:
        node, pos = self.root, 0
        while pos < len(key):
            first = key[pos:pos + 8]
            child = node.children.get(first)
            if child is None:
                node.children[first] = _Node(key[pos:], node, stamp)
                self.size += (len(key) - pos) // 8
                return
            k = _common_prefix(child.label, key, pos)
            if k < len(child.label):
                child = self._split(node, child, k)
            child.stamp = stamp
            node, pos = child, pos + k

    @staticmethod
    def _split(parent: _Node, child: _Node, k: int) -> _Node:
        mid = _Node(child.label[:k], parent, child.stamp)
        child.label = child.label[k:]
        child.parent = mid
        mid.children[child.label[:8]] = child
        parent.children[mid.label[:8]] = mid
        return mid

    def evict(self, max_tokens: int) -> None:
        """Drop least recently used leaves until the tree holds max_tokens or fewer."""
        if self.size <= max_tokens:
            return
        heap = [(n.stamp, id(n), n) for n in self._leaves()]
        heapq.heapify(heap)
        while heap and self.size > max_tokens:
            _, _, node = heapq.heappop(heap)
            parent = node.parent
            del parent.children[node.label[:8]]
            self.size -= len(node.label) // 8
            if parent is not self.root and not parent.children:
                heapq.heappush(heap, (parent.stamp, id(parent), parent))

    def _leaves(self) -> list[_Node]:
        out, stack = [], list(self.root.children.values())
        while stack:
            n = stack.pop()
            if n.children:
                stack.extend(n.children.values())
            else:
                out.append(n)
        return out


def _mark_lengths(n: int) -> list[int]:
    """The lengths at which a prompt of n tokens is marked: powers of two up to 128, then every 256 tokens, so that the
    engines holding a session are told from the many that hold only its system prompt. Called by: CacheAware."""
    return [length for length in (1, 2, 4, 8, 16, 32, 64, 128) if length <= n] + list(range(256, n + 1, 256))


def _mark(key: bytes, length: int) -> int:
    """Stands for the first `length` tokens of key: equal for equal starts, and seldom equal for others. The last 16 of
    them are enough for that, and cost the same however long the prompt is. Called by: CacheAware."""
    return hash((length, key[max(length - 16, 0) * 8:length * 8]))


def _common_prefix(label: bytes, key: bytes, pos: int) -> int:
    """Bytes label shares with key[pos:], in whole tokens. The first token is
    known to match (children are keyed by it)."""
    n = min(len(label), len(key) - pos) // 8
    if label[:n * 8] == key[pos:pos + n * 8]:
        return n * 8
    lo, hi = 1, n  # the first lo tokens match, the first hi do not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if label[:mid * 8] == key[pos:pos + mid * 8]:
            lo = mid
        else:
            hi = mid
    return lo * 8


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def _url(engine_id: int) -> str:
    return f"http://augur-engine-{engine_id}"


def _prompt_key(call) -> str:
    return "request_hash:" + hashlib.blake2b(PrefixTree.key(call.prompt_ids), digest_size=8).hexdigest()


def _hash_key(call, session_ids: bool) -> str:
    """The router's key: the x-session-id header if the client sends one, else the request body."""
    if session_ids and call.session_id is not None:
        return f"header:x-session-id:{call.session_id}"
    return _prompt_key(call)


class ConsistentHash(_Policy):
    def __init__(self, session_ids: bool = True) -> None:
        super().__init__()
        self.session_ids = session_ids
        self._engine_ids: tuple = ()
        self._points: list[int] = []
        self._owners: list[int] = []

    def _build_ring(self, engines) -> None:
        ids = tuple(e.engine_id for e in engines)
        if ids == self._engine_ids:
            return
        ring = {}
        for eid in ids:  # on a collision the later engine takes the point, as in the router
            for i in range(VIRTUAL_NODES):
                ring[_hash64(f"{_url(eid)}:{i}")] = eid
        self._points = sorted(ring)
        self._owners = [ring[p] for p in self._points]
        self._engine_ids = ids

    def choose(self, call, engines, now_ns):
        self._build_ring(engines)
        i = bisect.bisect_left(self._points, _hash64(_hash_key(call, self.session_ids)))
        return self._owners[i % len(self._points)]


class RendezvousHash(_Policy):
    def __init__(self, session_ids: bool = True) -> None:
        super().__init__()
        self.session_ids = session_ids

    def choose(self, call, engines, now_ns):
        key = _hash_key(call, self.session_ids)
        best_score, best = -1, None
        for e in engines:  # the last of equal scores wins, as Rust's max_by_key
            score = _hash64(f"{key}:{_url(e.engine_id)}")
            if score >= best_score:
                best_score, best = score, e.engine_id
        return best


class StickyLeastLoaded(_Policy):
    def __init__(self, session_expiry_s: float = 7200.0, session_ids: bool = True) -> None:
        super().__init__()
        self.expiry_ns = int(session_expiry_s * S)
        self.session_ids = session_ids
        self.sessions: dict[str, list] = {}  # session id -> [engine id, last access ns]
        self.active: dict[int, int] = defaultdict(int)  # sessions per engine
        self._last_sweep: int | None = None

    def choose(self, call, engines, now_ns):
        self._sweep(now_ns)
        sid = call.session_id if self.session_ids else None
        if sid is None:
            return self._fewest_sessions(engines, _prompt_key(call))  # not remembered
        held = self.sessions.get(sid)
        if held is not None:
            if held[0] in {e.engine_id for e in engines} and now_ns - held[1] < self.expiry_ns:
                held[1] = now_ns
                return held[0]
            self._drop(sid)
        eid = self._fewest_sessions(engines, sid)
        self.sessions[sid] = [eid, now_ns]
        self.active[eid] += 1
        return eid

    def _fewest_sessions(self, engines, tie_key: str) -> int:
        """Fewest active sessions; among those the highest hash of (tie_key, engine)."""
        best_key, best = None, None
        for e in engines:
            k = (self.active[e.engine_id], -_hash64(f"{tie_key}:{_url(e.engine_id)}"))
            if best_key is None or k < best_key:
                best_key, best = k, e.engine_id
        return best

    def _sweep(self, now_ns: int) -> None:
        if self._last_sweep is not None and now_ns - self._last_sweep < SWEEP_NS:
            return
        self._last_sweep = now_ns
        for sid in [s for s, (_, t) in self.sessions.items() if now_ns - t >= self.expiry_ns]:
            self._drop(sid)

    def _drop(self, sid: str) -> None:
        eid, _ = self.sessions.pop(sid)
        self.active[eid] -= 1


class KvIndex:
    """Which engines hold each KV block, per tier, from vLLM's KV events: BlockStored adds its block hashes to the tier
    named by its ``medium`` (None or GPU: the GPU), BlockRemoved takes them out, AllBlocksCleared empties every tier of
    that engine. A hash is counted per announcement and gone when the last one is removed: vLLM can hold two copies of a
    block, and a connector announces its own. One index for all engines, by block, so that a prompt is looked up once
    and not once per engine. Called by: KvAware."""

    def __init__(self) -> None:
        # tier -> block hash -> its engines: ~id for one engine (nearly every block), a bit mask of ids for several
        self.tiers: dict[str, dict] = defaultdict(dict)
        self.copies: Counter = Counter()  # (tier, engine id, hash) -> announcements beyond the first

    @staticmethod
    def tier(medium) -> str:
        return "GPU" if medium is None else medium

    def apply(self, eid: int, events) -> None:
        from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored
        for ev in events:
            if isinstance(ev, BlockStored):
                tier = self.tier(ev.medium)
                self._store(tier, self.tiers[tier], eid, ev.block_hashes)
            elif isinstance(ev, BlockRemoved):
                tier = self.tier(ev.medium)
                self._remove(tier, self.tiers[tier], eid, ev.block_hashes)
            elif isinstance(ev, AllBlocksCleared):
                for k in [k for k in self.copies if k[1] == eid]:
                    del self.copies[k]
                for tier, held in self.tiers.items():
                    self._remove(tier, held, eid, [h for h in held if self.holds(tier, eid, h)])

    def _store(self, tier: str, held: dict, eid: int, hashes) -> None:
        for h in hashes:
            v = held.get(h)
            if v is None:
                held[h] = ~eid
            elif v == ~eid or v > 0 and v >> eid & 1:
                self.copies[tier, eid, h] += 1
            else:
                held[h] = _mask(v) | 1 << eid

    def _remove(self, tier: str, held: dict, eid: int, hashes) -> None:
        for h in hashes:
            v = held.get(h)
            if v is None or not (v == ~eid or v > 0 and v >> eid & 1):
                continue
            k = (tier, eid, h)
            if self.copies and k in self.copies:
                self.copies[k] -= 1
                if not self.copies[k]:
                    del self.copies[k]
            elif v < 0:
                del held[h]
            else:
                v ^= 1 << eid
                held[h] = v if v & (v - 1) else ~(v.bit_length() - 1)

    def holds(self, tier: str, eid: int, h) -> bool:
        return bool(_mask(self.tiers[tier].get(h)) >> eid & 1) if tier in self.tiers else False

    def runs(self, hashes: list) -> list[tuple[int, int]]:
        """How far each engine holds these blocks on its GPU from the first one on: (blocks, mask of the engines that
        hold exactly so many in a row). Engines without the first block are left out."""
        gpu, out = self.tiers["GPU"], []
        alive = _mask(gpu.get(hashes[0])) if hashes else 0
        for d, h in enumerate(hashes):
            if not alive:
                return out
            v = gpu.get(h)
            stay = 0 if v is None else alive & (v if v > 0 else 1 << ~v)
            if stay != alive:
                out.append((d, alive ^ stay))
                alive = stay
        if alive:
            out.append((len(hashes), alive))
        return out


def _mask(held) -> int:
    """The engines of a KvIndex entry as a bit mask. Called by: KvIndex, KvAware."""
    return 0 if held is None else held if held > 0 else 1 << ~held


def _ids(mask: int) -> np.ndarray:
    """The ids in a bit mask of engines, lowest first. Called by: KvAware."""
    raw = np.frombuffer(mask.to_bytes((mask.bit_length() + 7) // 8, "little"), np.uint8)
    return np.flatnonzero(np.unpackbits(raw, bitorder="little"))


# Fraction of a token the router credits for a block held in each tier (kv_aware.rs TransferCredits).
KV_CREDITS = {"GPU": 1.0, "CPU": 0.8, "STORAGE": 0.3}


class KvAware(_Policy):
    """The vLLM Router's kv-aware policy (kv_aware.rs), greedy (temperature 0).

    Ported from the router: a request's cost on an engine is
    ``(new_prefill_tokens + active_prefill_tokens) * (batchsize + 1)`` and the
    cheapest engine wins. ``new_prefill_tokens`` is the prompt less the tokens
    the engine already holds: the prompt's longest run of block hashes from
    block 0 on the GPU, capped at ``(prompt - 1) // block_size`` blocks (the last
    token is always computed), plus the run continuing past it in the CPU tier
    at 0.8 of a token per token (1.0 for the GPU; 0.3 for a storage tier). The
    run is the engine's own: here the index is built from the real vLLM engines'
    KV events (BlockStored / BlockRemoved / AllBlocksCleared, and the offload
    connector's CPU-tier ones), so what the policy sees is what vLLM's block
    pool and offload manager announced, once the step announcing it has landed.
    ``active_prefill_tokens`` is the new prefill of this engine's calls that
    have not produced a token yet; ``batchsize`` is the larger of the calls in
    flight (routed, response not finished) and the engine's waiting + running
    requests. If every cost is zero, or one is, the zero-cost engines go first
    ranked by (active prefill, batch size).

    Exact ties are broken at random, as in the router. Different from it: block hashes are vLLM's own (sha256 of the token ids,
    chained), the hash a vLLM engine publishes, since the router must match
    what the engines announce; the router's FNV prompt fingerprint is only its
    memo key; no LoRA or cache salt; with prefill/decode, the policy
    places prefills only (decode engines are placed by the least-loaded rule,
    as the router's pick_decode does by load).
    Calls: KvIndex. Fed by: Coordinator._on_step_done (observe, first_token).
    """

    needs = "engines"

    def __init__(self, credits: dict | None = None, seed: int = 0) -> None:
        super().__init__()
        self.rng = random.Random(seed)
        self.credits = dict(KV_CREDITS if credits is None else credits)
        self.index = KvIndex()
        self._hashed: dict[str, tuple] = {}  # session id -> what the block hasher keeps of its last prompt
        self._prefill_of: dict[str, tuple[int, int]] = {}  # call id -> (engine, its new prefill tokens still counted)
        self.events_seen: dict[str, int] = defaultdict(int)  # BlockStored events by medium (diagnostic)
        self._position: dict[int, int] = {}  # engine id -> its place among the engines
        # by position: calls in flight, and the new prefill tokens of calls without a first token yet
        self._flying = self._prefill = np.zeros(0, np.int64)

    def observe(self, engine_id: int, events) -> None:
        from vllm.distributed.kv_events import BlockStored
        for ev in events:
            if isinstance(ev, BlockStored):
                self.events_seen[self.index.tier(ev.medium)] += len(ev.block_hashes)
        self.index.apply(engine_id, events)

    def _count(self, eid: int, by: int) -> None:
        super()._count(eid, by)
        self._flying[self._position[eid]] += by

    def first_token(self, call, at_ns: int) -> None:
        held = self._prefill_of.get(call.call_id)
        if held is not None:
            self._prefill[self._position[held[0]]] -= held[1]
            self._prefill_of[call.call_id] = (held[0], 0)

    def _apply_releases(self, now_ns: int) -> None:
        while self._releases and self._releases[0][0] <= now_ns:
            cid = heapq.heappop(self._releases)[2]
            eid = self._engine_of.pop(cid, None)
            if eid is not None:
                self._count(eid, -1)
            held = self._prefill_of.pop(cid, None)
            if held is not None:
                self._prefill[self._position[held[0]]] -= held[1]

    def _place(self, engines) -> None:
        """Called by: choose, at the first call."""
        if not self._position:
            self._position = {e.engine_id: i for i, e in enumerate(engines)}
            self._flying, self._prefill = np.zeros(len(engines), np.int64), np.zeros(len(engines), np.int64)
            self._place_of = np.full(max(self._position) + 1, -1)
            self._place_of[list(self._position)] = list(self._position.values())
            self._block_sizes = {getattr(getattr(e, "spec", None), "block_size", 16) for e in engines}
        elif len(engines) != len(self._position):
            raise ValueError("kv-aware routing needs the same engines for every call")

    def _credited_tokens(self, eid: int, hashes: list, n: int, block_size: int) -> float:
        """What one engine's blocks are worth to a prompt of n tokens. Called by: _new_tokens."""
        holds, cap = self.index.holds, max(n - 1, 0) // block_size
        d = 0
        while d < len(hashes) and d < cap and holds("GPU", eid, hashes[d]):
            d += 1
        best = 0.0  # the slower tier whose own run past the GPU prefix is worth the most; runs are not joined across tiers
        for tier, credit in self.credits.items():
            if tier == "GPU":
                continue
            i = d
            while i < len(hashes) and holds(tier, eid, hashes[i]):
                i += 1
            best = max(best, (i - d) * credit)
        return min((d + best) * block_size, float(max(n - 1, 0)))

    def _new_tokens(self, call, engines) -> np.ndarray:
        """The prompt's tokens each engine would have to compute, by position. Called by: choose."""
        n = len(call.prompt_ids)
        new = np.full(len(engines), n, np.int64)
        hasher = getattr(engines[0], "block_hasher", None)
        hashes, kept = hasher(call.prompt_ids, self._hashed.get(call.session_id)) if hasher is not None else ([], None)
        if call.session_id is not None and kept is not None:
            self._hashed[call.session_id] = kept
        if not hashes:
            return new
        if len(self._block_sizes) == 1 and not any(held for tier, held in self.index.tiers.items() if tier != "GPU"):
            size = next(iter(self._block_sizes))
            for blocks, mask in self.index.runs(hashes[:max(n - 1, 0) // size]):
                ids = _ids(mask)
                at = self._place_of[ids[ids < len(self._place_of)]]
                new[at[at >= 0]] = n - blocks * size
            return new
        # blocks in slower tiers too: one by one, over the engines holding the first block somewhere
        some = 0
        for held in self.index.tiers.values():
            some |= _mask(held.get(hashes[0]))
        for eid in _ids(some).tolist() if some else ():
            i = self._position.get(eid)
            if i is not None:
                size = getattr(getattr(engines[i], "spec", None), "block_size", 16)
                new[i] = n - int(self._credited_tokens(eid, hashes, n, size))
        return new

    def choose(self, call, engines, now_ns):
        self._place(engines)
        new = self._new_tokens(call, engines)
        ptoken = new + self._prefill
        # An engine's batch is at least its calls in flight, which gives each cost a lower bound: the engine's own count
        # of requests is asked for only where that bound can still win.
        weight, floor = ptoken, ptoken * (self._flying + 1)
        zero = ptoken == 0
        if zero.any():  # engines without a cost go first, by batch
            weight, floor = np.ones_like(ptoken), np.where(zero, self._flying + 1, np.iinfo(np.int64).max)
        cost: dict[int, int] = {}
        least = int(floor.min())
        for _ in range(2):  # the lowest bound's true cost, then whatever could be as cheap
            for i in np.flatnonzero(floor <= least).tolist():
                if i not in cost:
                    cost[i] = int(weight[i]) * (max(int(self._flying[i]), engines[i].load()) + 1)
            least = min(cost.values())
        pick = self._pick_tied(sorted(i for i, c in cost.items() if c == least))
        self._prefill[pick] += new[pick]
        eid = engines[pick].engine_id
        self._prefill_of[call.call_id] = (eid, int(new[pick]))
        return eid


ROUTERS = {
    "round-robin": RoundRobin,
    "least-loaded": LeastLoaded,
    "random": RandomChoice,
    "power-of-two": PowerOfTwo,
    "cache-aware": CacheAware,
    "consistent-hash": ConsistentHash,
    "rendezvous-hash": RendezvousHash,
    "sticky-least-loaded": StickyLeastLoaded,
    "kv-aware": KvAware,
}


def make_router(name: str, **options) -> Router:
    """The named policy with the options it takes; the rest are ignored, so
    the CLI can pass every router option to any policy. Called by: cli.main."""
    if name == "sharing-aware":
        from augur.sim.share_router import SharingAware as cls  # it builds on this module
    else:
        cls = ROUTERS[name]
    accepted = inspect.signature(cls.__init__).parameters
    return cls(**{k: v for k, v in options.items() if k in accepted})
