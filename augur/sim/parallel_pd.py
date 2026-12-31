"""Prefill/decode engines with the decode engines in worker processes, with the output of one process.

Decode engines take nearly all the CPU time (92% on 4 + 12 engines with SWE-bench sessions), so the prefill engines stay in
the main process, which runs them with the coordinator's own loop, next to the arrivals, both routers and the sessions. The two sides meet
in three ways:

* A prefill engine's last step hands its call to a decode engine, in the same instant. Main reaches that instant first, has
  the workers finish it too (the decode router may read their load), routes the call and sends it on.
* A pull that ends frees the prefill engine's blocks. The decode engine's step that starts the pull fixes when it ends, at
  least the link's latency later. So main may run until the earliest landing of an engine that has a call whose pull has
  not started, plus that latency.
* A finished call releases its session's next one, a delivery latency and a tool wait later (with a client cap, a slot).
  It cannot finish before its engine's next landing plus a step per further token (parallel.step_floor).

Main goes as far as the last two allow. The workers go no further than main's next event, where the next handover may be.
"""

from __future__ import annotations

import heapq
import time
from collections import defaultdict

from augur.sim.coordinator import ARRIVAL, STEP_DONE, TRANSFER_DONE, Coordinator, _Event
from augur.sim.parallel import INF, _least_toks, _Shard, receive, start_workers, step_floor, stop_workers
from augur.trace.metrics import CallRecord


class _DecodeShard(_Shard):
    """The coordinator's loop over some of the decode engines."""

    def __init__(self, engines, delivery_ns: int, kv: bool, link) -> None:
        super().__init__(engines, delivery_ns, kv)
        self.pd_link = link
        self._pass = 0  # 1 while the engines start steps a second time in an instant, after a handover
        self._land: dict[int, int] = {}  # engine -> when its step in flight lands
        self._unpulled: dict[str, object] = {}  # call id -> its engine, until its pull starts
        self._pulls: list[tuple] = []
        self._loads: dict[int, int] = {}  # as main knows them
        self._touched: set = set()  # engines that stepped or took a call since main last heard their load
        self._on: dict[int, set] = {e.engine_id: set() for e in engines}  # engine -> its calls main acts on when they finish
        self._after: dict[int, int] = {}  # engine -> how long after its next landing it can be before main acts on one

    def _engine_request_id(self, call_id: str, eng) -> str:
        return call_id + "@d"

    def _push(self, t, prio, kind, payload) -> None:
        super()._push(t, prio, kind, payload)
        if prio == STEP_DONE:
            eid = payload[0].engine_id
            self._pushed_at[eid, t] = 2 * self.now + self._pass  # the second pass's steps come after all of the first's
            self._land[eid] = t

    def _set_step_clock(self, eng, gpu_free_ns: int) -> None:
        self._touched.add(eng)
        super()._set_step_clock(eng, gpu_free_ns)

    def _on_step_done(self, ev) -> None:
        super()._on_step_done(ev)
        self._after.pop(ev.payload[0].engine_id, None)

    def _released(self, first: int) -> int:
        """The earliest one of the calls with a ``w`` can finish, plus that w. ``first``: the shard's next event."""
        best = INF
        for eid, cids in self._on.items():
            if not cids:
                continue
            eng, after = self.by_id[eid], self._after.get(eid)
            if after is None:
                after = self._after[eid] = min(self.w[c][0] + step_floor(
                    eng, _least_toks(self._calls[c]) - len(self._records[c].token_times), 1) for c in cids)
            best = min(best, (self._land[eid] if eng.busy else first) + after)
        return best

    def _start_transfers(self, eng) -> None:
        for rid, blocks, prefill, prefill_rid in eng.ctx.new_recvs:
            if rid in self._xfers_started:
                continue
            self._xfers_started.add(rid)
            self._unpulled.pop(self._cid(rid), None)
            end = self.now + self.pd_link.transfer_ns(blocks * eng.ctx.kv_block_bytes)
            self._pulls.append((end, self.now, self._pass, eng.engine_id, prefill, prefill_rid))  # main tells the prefill side
            self._push(end, TRANSFER_DONE, "kv_pull", (eng, rid, None, None))

    def _finish(self, call_id, rec, eng, aborted: bool = False) -> None:
        super()._finish(call_id, rec, eng, aborted)
        self._on[eng.engine_id].discard(call_id)
        self._unpulled.pop(call_id, None)
        self._xfers_started.discard(call_id + "@d")

    def handle(self, msg) -> tuple:
        """("adv", until): run every instant before it. ("take", t, calls): the calls handed over at t, once every engine
        started its steps there. Called by: parallel._serve."""
        if msg[0] == "adv":
            self._drain(None if msg[1] >= INF else msg[1])
        else:
            _, self.now, calls = msg
            for eid, call, params, w in calls:
                self._take(self.by_id[eid], call, params, w)
            self._pass = 1
            self._start_steps()
            self._pass = 0
        first = self._q[0].t if self._q else INF
        unpulled = min((self._land[e.engine_id] if e.busy else first for e in self._unpulled.values()), default=INF)
        loads = {}
        for e in self._touched:
            n = e.load()
            if self._loads.get(e.engine_id, 0) != n:
                self._loads[e.engine_id] = loads[e.engine_id] = n
        self._touched.clear()
        landings, self.landings, pulls, self._pulls = self.landings, [], self._pulls, []
        return landings, pulls, loads, first, unpulled, self._released(first)

    def _take(self, eng, call, params, w) -> None:
        cid = call.call_id
        self._touched.add(eng)
        if w is not None:
            self.w[cid] = (w, eng)
            self._on[eng.engine_id].add(cid)
            self._after.pop(eng.engine_id, None)
        self._records[cid] = CallRecord(num_id=0, call_id=cid, instance_id=eng.engine_id, model=eng.spec.model_name,
                                        input_toks=len(call.prompt_ids), output_toks=call.output_toks, arrival_ns=0)
        self._calls[cid] = call
        self._call_engine[cid] = self._unpulled[cid] = eng
        eng.add(call, self.now, request_id=cid + "@d", kv_transfer_params=params)


class PDCoordinator(Coordinator):
    def __init__(self, *args, workers: int, build, **kw) -> None:
        super().__init__(*args, **kw)
        self._build = build  # ids -> the decode engines of that worker, built in it
        self.engines = self.prefill_engines  # those this process steps
        self.workers = min(workers, len(self.decode_engines))
        self._owner = {e.engine_id: i % self.workers for i, e in enumerate(self.decode_engines)}
        self._kv = hasattr(self.router, "first_token")  # the router hears of the decode engines' first tokens and KV
        self._ctx = (0, 0, 0, 0)  # what an event pushed now is keyed by, as in ParallelCoordinator
        self._reached = 0  # the workers have done every instant before this
        self._next_event = [INF] * self.workers
        self._unpulled = [INF] * self.workers  # each worker's earliest step that may start a pull
        self._released = [INF] * self.workers  # each worker's earliest end of a call main acts on, plus its tool wait
        self._takes: dict[int, list] = {}  # worker -> the calls handed over in this instant
        self._load: dict[int, int] = defaultdict(int)
        for e in self.decode_engines:
            e.load = lambda e=e: self._load[e.engine_id]

    def _push(self, t, prio, kind, payload) -> None:
        heapq.heappush(self._q, _Event(t, prio, (*self._ctx, next(self._seq)), kind, payload))

    def _release(self, call, exact: bool = True) -> None:
        # shortcuts: see parallel.unsupported, and ParallelCoordinator._release for the delivery latency.
        if call.cancel_after_ns is not None:
            raise ValueError("--workers > 1 does not support prefill/decode engines with calls that are cancelled")
        if self.delivery_latency_ns == 0 and (call.session_id is not None or self.max_concurrency):
            raise ValueError("--workers > 1 needs --delivery-latency-ms > 0 for sessions and --max-concurrency")
        super()._release(call, exact)

    def _on_arrival(self, ev) -> None:
        if ev.kind != "decode_dispatch":
            self._ctx = (ev.t, 0, 0, 0)
            return super()._on_arrival(ev)
        cid, params = ev.payload
        if self._reached <= ev.t:
            self._advance(ev.t + 1)
        call = self._calls[cid]
        d = self._pick(self.decode_router, call, self.decode_engines)
        self._call_engine[cid] = d
        self._records[cid].instance_id = d.engine_id
        self._load[d.engine_id] += 1
        # how long after the call ends main acts on it, beyond the delivery: a client's slot at once, a session's next call
        s = self._sessions.get(call.session_id)
        w = 0 if self.max_concurrency else call.tool_wait_ns if s is not None and s.next_index < len(s.sub_requests) else None
        self._takes.setdefault(self._owner[d.engine_id], []).append((d.engine_id, call, params, w))

    def _start_steps(self) -> None:
        if self._takes:
            takes, self._takes = self._takes, {}
            for i, calls in takes.items():
                self._conns[i].send(("take", self.now, calls))
            self._collect(takes)
        self._ctx = (self.now, 4, 0, 0)
        super()._start_steps()

    def _advance(self, until: int) -> None:
        """The workers run every instant before ``until``."""
        self._reached = until
        due = [i for i, t in enumerate(self._next_event) if t < until]
        for i in due:
            self._conns[i].send(("adv", until))
        self._collect(due)

    def _collect(self, workers) -> None:
        """Read the workers' answers; apply their landings in the single-process order."""
        landings = []
        for i in workers:
            lands, pulls, loads, self._next_event[i], self._unpulled[i], self._released[i] = receive(self._conns[i])
            landings += lands
            self._load.update(loads)
            for end, start, second, eid, prefill, rid in pulls:
                heapq.heappush(self._q, _Event(end, TRANSFER_DONE, (start, second, eid, next(self._seq)), "kv_sent",
                                               (self._by_vllm_id[prefill], rid)))
        landings.sort(key=lambda land: land[:4])
        now, ctx = self.now, self._ctx
        for t, phase, at, eid, events, firsts, done in landings:
            self.now, self._ctx = t, (t, phase, at, eid)
            if events:
                self.router.observe(eid, events)
            for cid in firsts:
                self.router.first_token(self._calls[cid], t)
            for cid, _, _, preempted, times, _ in done:
                rec = self._records[cid]
                rec.num_preemptions += preempted
                rec.token_times = times
                self._finish(cid, rec, self._call_engine[cid])
        self.now, self._ctx = now, ctx

    def _loop(self) -> None:
        while True:
            t = self._q[0].t if self._q else INF
            # Before `known`, nothing the workers have yet to do can make main act. They stop there too: a prefill engine out
            # of blocks has no event queued, and the pull that frees them may be followed by a handover.
            known = min(min(self._released) + self.delivery_latency_ns, min(self._unpulled) + self.pd_link.latency_ns)
            # a kv-aware router hears of every decode landing, so with one main never runs ahead
            if t < INF and t < (min(known, self._reached + 1) if self._kv else known):
                self._drain(t + 1)
            elif t >= INF and min(self._next_event) >= INF:
                return
            else:
                self._advance(min(t, known))

    def run(self):
        t0 = time.perf_counter()
        delivery, kv, link = self.delivery_latency_ns, self._kv, self.pd_link
        start_workers(self, [[e for e, w in self._owner.items() if w == i] for i in range(self.workers)],
                      lambda engines: _DecodeShard(engines, delivery, kv, link))
        try:
            self._pull_entry()
            self._loop()
        except BaseException:
            stop_workers(self, False)
            raise
        stop_workers(self, True)
        if self._records:
            raise RuntimeError(f"{len(self._records)} calls never finished (e.g. {next(iter(self._records))})")
        self.wall_s = time.perf_counter() - t0
        return self.recorder
