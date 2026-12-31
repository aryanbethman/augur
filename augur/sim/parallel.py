"""Engines in worker processes, with the output of one process.

The main process keeps the workload, the router and the recorder, and runs the usual event queue for the events
that involve no engine: arrivals, session calls, and the end of the front end (a call reaching its engine).
Workers (forked, so they inherit the built engines) each own a share of the engines and run the coordinator's own
loop on them (``_Shard``). Main tells a worker which calls reach which engine and when, and asks it to advance to a
virtual time E, meaning: every instant before E done, none at E. The worker answers with what happened in
between: step landings, in the order the single-process queue would have applied them, and what the router needs.

Why the order is the same. Engines meet only through the router and through sessions, and both act on main:

* An event of the main queue gets the key of the instant that pushed it (time, phase, ...), which is the order of
  the single-process queue's sequence numbers. Landings are merged across workers by that same key.
* A completion at time t makes the router's release at t + delivery and a session's next call at
  t + delivery + tool wait. So once every completion before H is known, nothing unknown can reach the router or the
  queue before H + delivery: that is how far main may run ahead of the workers. Better, a call cannot finish before
  its engine's next landing plus one step per further token it still needs (each step lasts at least the time
  ``set_gpu_floor`` gives, a synchronous one the step CPU time on top, and gives at most 1 + speculated tokens). Workers report the earliest such time plus the tool wait of the
  call's successor (``_Shard.bound``), and main may run to that plus delivery.
* ``Router.needs`` says what a placement reads. "none": nothing from the engines (round-robin, hashes, ...), so
  main routes a whole window at once. "completions": in-flight counts, which are exact inside that window.
  "engines": the engines' queue lengths and KV events at the arrival. A call routed at t reaches its engine no earlier than
  t + the front end's delay, so the workers run that far past the next arrival, report every change with its time, and main
  replays landings, load changes and arrivals in time order (``_replay``); without a delay they stop at every arrival.
  "load": only waiting + running requests, which change only when a call finishes (``_Shard.bound(finish=True)``
  says the earliest that can happen), so the workers report their loads and main routes every arrival up to then.

A call its client gives up on (cancel_after_ns, --request-timeout-s) is aborted by its worker, which knows when from the
call itself; the end reaches main as a landing does. A client cap (--max-concurrency) makes main act on every
completion, as a router counting calls in flight does.

An engine at an arrival's instant is seen as the single-process loop sees it: its events before that instant are
done, those at it are not (arrivals come first within an instant).
"""

from __future__ import annotations

import copy
import gc
import heapq
import itertools
import multiprocessing as mp
import time
import traceback
from array import array
from collections import defaultdict, deque
from types import SimpleNamespace

from augur.cost import SeqWork, StepShape
from augur.sim.coordinator import ARRIVAL, STEP_DONE, Coordinator, _Event, install_step_log_clock
from augur.trace.metrics import CallRecord, pack_times

INF = 1 << 62
WINDOW_NS = 1_000_000_000  # without sessions or in-flight counts to wait for, how much arrival time main ships at once


def set_gpu_floor(engines) -> None:
    """Give each engine's ctx ``gpu_floor_ns``: less than the GPU time of any step it can take, half the cost model's price of the
    smallest ones. ``_Shard._log_step`` checks every step against it, so a wrong one stops the run. DP ranks have none (their
    rounds are priced together). Called by: _serve, RemoteEngine."""
    floors: dict[int, int] = {}
    for e in engines:
        ctx, key = e.ctx, id(e.ctx.cost)
        if e.spec.data_parallel_size > 1:
            ctx.gpu_floor_ns = 0
            continue
        if key not in floors:
            cost = copy.deepcopy(ctx.cost)  # these are no steps of the run
            floors[key] = min(cost.step_ns(StepShape(seqs=(SeqWork(1, before, decode),)))
                              for before, decode in ((1, True), (1024, True), (0, False), (1024, False)))
        scale = getattr(ctx, "step_time_scale", 1.0) * min([1.0, *(getattr(ctx, "class_scales", None) or {}).values()])
        ctx.gpu_floor_ns = int(floors[key] * scale / 2)


def step_floor(eng, tokens: int, done: int = 0, start: bool = False) -> int:
    """Least virtual time until `tokens` more output tokens have landed on `eng`, less `done` steps already counted (the
    landing in flight). A step gives at most 1 + speculated tokens and lasts at least ``gpu_floor_ns``, a synchronous one its CPU
    time on top. With `start`, until the step that gives the last one starts: an async engine schedules ahead of its
    landings, so then it has no floor."""
    if start and eng.async_sched:
        return 0
    return (max(0, -(-tokens // (1 + eng.ctx.spec_k)) - done)
            * (eng.ctx.gpu_floor_ns + (0 if eng.async_sched else eng.ctx.cpu_fixed_ns)))


def _least_toks(call) -> int:
    """Fewest output tokens the call can end with: a structured one may stop at its grammar's end token."""
    return 1 if call.structured is not None else call.output_toks


def unsupported(a) -> str | None:
    """Why this configuration cannot use --workers > 1, or None. Called by: cli.main."""
    if a.prefill_engines or a.decode_engines:
        # shortcut: a give-up can fall between the two halves of a call, on engines of two processes, and pulls that share a
        # link end when the others let them, not at a time known when they start. No latency: a pull could end as it starts.
        for used, what in ((a.request_timeout_s, "--request-timeout-s"), (a.pd_contention != "none", "--pd-contention"),
                           (a.pd_link_latency_ns <= 0, "--pd-link-latency-ns 0"),
                           (a.kv_tier_shared_by > 1, "--kv-tier-shared-by")):
            if used:
                return f"--workers > 1 does not support prefill/decode engines with {what}"
    # shortcut: the fabric and the replayed logs are shared state across engines (and ASTRA-Sim is a process of its own).
    if a.contention == "on" or a.replay_durations or a.replay_arrivals or a.cost == "llmservingsim" or a.lss_loop_compat:
        return "--workers > 1 does not support --contention on, replay, --cost llmservingsim or --lss-loop-compat"
    return None


class RemoteEngine:
    """An engine of a worker as main sees it: the id, the load the router reads, and what the run's summary and step
    logs take from it (filled when the workers finish). ``first`` is one real engine of its kind (of the run, or of its
    --engine-group), for what is the same on all of them: config, cost model, block hasher."""

    def __init__(self, engine_id: int, first) -> None:
        self.engine_id, self.spec, self.max_model_len = engine_id, first.spec, first.max_model_len
        self.vllm_config, self.async_sched, self.block_hasher = first.vllm_config, first.async_sched, first.block_hasher
        self.ctx = SimpleNamespace(cost=first.ctx.cost, offload=None, output_ids={}, recorded=set())
        self.ctx.spec_k, self.ctx.cpu_fixed_ns = getattr(first.ctx, "spec_k", 0), getattr(first.ctx, "cpu_fixed_ns", 0)
        self.ctx.step_time_scale, self.ctx.class_scales = first.ctx.step_time_scale, first.ctx.class_scales
        if not hasattr(first.ctx, "gpu_floor_ns"):
            set_gpu_floor([first])
        self.ctx.gpu_floor_ns = first.ctx.gpu_floor_ns
        self.busy, self.idle_since, self.admitting = False, None, 0
        self.steps, self.sched_cpu_s, self.step_log = 0, 0.0, None

    @property
    def vllm_engine_id(self) -> str:
        return f"augur-{self.engine_id}"


class _NoWorkload:
    def entries(self):
        return iter(())


class _Tap:
    """The router as a worker sees it: remembers what a landing tells the router, for main to tell the real one."""

    def __init__(self, kv: bool) -> None:
        self.kv, self.events, self.firsts = kv, None, []

    def observe(self, engine_id, events) -> None:
        self.events = events

    def first_token(self, call, at_ns) -> None:
        if self.kv:
            self.firsts.append(call.call_id)

    def release(self, call, at_ns=0) -> None:
        pass


class _Shard(Coordinator):
    """The coordinator's loop over some of the engines. Calls arrive as "wadmit" events from main; a step landing is
    queued in ``landings`` as (time, phase, push time, engine, KV events, first tokens, finished calls) for main."""

    def __init__(self, engines, delivery_ns: int, kv: bool, front_ns: int = 0) -> None:
        self._tap = _Tap(kv)
        super().__init__(engines, self._tap, _NoWorkload(), delivery_latency_ns=delivery_ns)
        self.front_ns = front_ns  # the client's disconnect takes this long to reach the engine
        self._gone: set[str] = set()  # calls given up before they reached their engine
        self._abort_at: dict[str, int] = {}  # call id -> when its abort reaches the engine, until it ends
        self._seq = itertools.count(1)  # 0 marks the landings the loop applies inline
        self.by_id = {e.engine_id: e for e in engines}
        self.queued = dict.fromkeys(self.by_id, 0)  # calls in the queue not yet in their engine
        self._pushed_at: dict[tuple[int, int], int] = {}  # (engine, landing time) -> when the step was started
        self.landings: list = []
        self._done: list = []
        self.w: dict[str, tuple] = {}  # call id -> (tool wait of its successor, or 0, and its engine)
        self._watch = False  # the router reads loads: report each change as (time, engine, load), -1 for before the window
        self._reported = dict.fromkeys(self.by_id, 0)  # as last reported
        self._stirred: set = set()  # engines whose load may have changed in this instant
        self.changes: list[tuple] = []

    def bound(self, until: int, finish: bool = False) -> int:
        """The earliest a call that has a ``w`` can finish, plus its w (module docstring); INF if none. With `finish`,
        every call counts, with w 0: the earliest time the load of an engine can drop. That is when the engine starts the
        step that ends a call (the scheduler applies a step's outputs at its start), one step before its landing."""
        calls = {cid: (0, self.by_id[r.instance_id]) for cid, r in self._records.items()} if finish else self.w
        if until >= INF or not (calls or finish and self._q):
            return INF
        land = {}
        # a call can also end by its client giving up: main hears of it at the abort, with no delivery on top. The + 1
        # lets main and the workers run through that instant (short of it, neither would ever reach the abort).
        best = min((t if finish else t - self.delivery_latency_ns + 1 for cid, t in self._abort_at.items()
                    if finish or cid in self.w), default=INF)
        for ev in self._q:
            if ev.kind in ("step_done", "dpa_done"):
                eid = ev.payload[0].engine_id
                land[eid] = min(land.get(eid, INF), ev.t)
            elif ev.kind == "wadmit":
                eng, call = ev.payload
                if finish or call.call_id in self.w:
                    best = min(best, ev.t + step_floor(eng, _least_toks(call), finish, start=finish) + (0 if finish else self.w[call.call_id][0]))
        for cid, (w, eng) in calls.items():
            rec = self._records.get(cid)
            if rec is not None:  # a call not yet in its engine is counted above
                left = _least_toks(self._calls[cid]) - len(rec.token_times)
                at = land.get(eng.engine_id)
                if finish:  # an async engine may start a step before the one in flight lands
                    at = at if not eng.async_sched else None
                    best = min(best, (at if at is not None else until) + step_floor(eng, left, 1 + (at is not None), start=True))
                else:
                    best = min(best, (at + step_floor(eng, left, 1) if at is not None else until + step_floor(eng, left)) + w)
        return best

    def _push(self, t, prio, kind, payload) -> None:
        if prio == STEP_DONE:
            self._pushed_at[payload[0].engine_id, t] = self.now
        super()._push(t, prio, kind, payload)

    def _log_step(self, eng, start, ns, sh) -> None:
        floor = eng.ctx.gpu_floor_ns + (0 if eng.async_sched else eng.ctx.cpu_fixed_ns)
        if sh is not None and sh.seqs and ns < floor:  # a step that only waits for KV gives no token, so it may be shorter
            raise RuntimeError(f"a step of {ns} ns is shorter than the {floor} ns the workers rely on: run with --workers 1")
        super()._log_step(eng, start, ns, sh)

    def handle(self, msg) -> tuple:
        """Main's request to advance, and the answer to it. Called by: _serve."""
        _, until, admits, needs = msg
        self._watch = needs in ("engines", "load")
        for t, eid, call, w in admits:
            self.ship(t, self.by_id[eid], call, w)
        self._note_loads(-1)
        self._drain(None if until >= INF else until)
        landings, self.landings, changes, self.changes = self.landings, [], self.changes, []
        return (landings, changes, self._q[0].t if self._q else INF, self.bound(until),
                self.bound(until, True) if needs == "load" else INF)

    def _note_loads(self, t: int) -> None:
        """Called by: handle (calls main just sent), _start_steps (the end of an instant)."""
        for e in self._stirred if self._watch else ():
            n = type(e).load(e) + self.queued[e.engine_id]  # not main's patched load
            if n != self._reported[e.engine_id]:
                self._reported[e.engine_id] = n
                self.changes.append((t, e.engine_id, n))
        self._stirred.clear()

    def _start_steps(self) -> None:
        super()._start_steps()
        self._note_loads(self.now)

    def _after_step(self, eng) -> None:
        self._stirred.add(eng)
        super()._after_step(eng)

    def ship(self, t: int, eng, call, w) -> None:
        """A call main routed here, reaching its engine at ``t``. Called by: handle."""
        self.queued[eng.engine_id] += 1
        self._stirred.add(eng)
        if w is not None:
            self.w[call.call_id] = (w, eng)
        if call.cancel_ns is not None:
            self._abort_at[call.call_id] = call.cancel_ns + self.front_ns
            self._push(call.cancel_ns + self.front_ns, ARRIVAL, "wabort", (eng, call))
        self._push(t, ARRIVAL, "wadmit", (eng, call))

    def _on_arrival(self, ev) -> None:
        if ev.kind == "wabort":
            eng, call = ev.payload
            self._stirred.add(eng)
            cid = call.call_id
            if cid not in self._abort_at:
                return  # finished before
            self._done = []
            if cid in self._records:
                self._on_abort(cid)
            else:  # still in the API server: its engine never sees it
                self._gone.add(cid)
                self._ended(cid)
                self._done.append((cid, None, 0, 0, array("q"), True))
            self.landings.append((ev.t, 0, 0, eng.engine_id, None, [], self._done))
            return
        if ev.kind != "wadmit":
            return super()._on_arrival(ev)
        eng, call = ev.payload
        self._stirred.add(eng)
        self.queued[eng.engine_id] -= 1
        if call.call_id in self._gone:
            self._gone.remove(call.call_id)
            return
        self._records[call.call_id] = CallRecord(num_id=0, call_id=call.call_id, instance_id=eng.engine_id,
                                                 model=eng.spec.model_name, input_toks=len(call.prompt_ids),
                                                 output_toks=call.output_toks, arrival_ns=0)
        self._calls[call.call_id] = call
        self._call_engine[call.call_id] = eng
        self._admit(eng, call)

    def _ended(self, call_id: str) -> None:
        self.w.pop(call_id, None)
        self._abort_at.pop(call_id, None)

    def _on_step_done(self, ev) -> None:
        self._stirred.add(ev.payload[0])
        eid = ev.payload[0].engine_id
        # A landing the loop applies inline (seq 0) comes after the queued ones of its instant, in engine order;
        # the queued ones in the order their steps were started.
        key = (ev.t, 3, 0, eid) if ev.seq == 0 else (ev.t, 2, self._pushed_at.pop((eid, ev.t)), eid)
        self._tap.events, self._tap.firsts, self._done = None, [], []
        super()._on_step_done(ev)
        if self._tap.events or self._tap.firsts or self._done:
            self.landings.append((*key, self._tap.events, self._tap.firsts, self._done))

    def _finish(self, call_id, rec, eng, aborted: bool = False) -> None:
        call = self._calls[call_id]
        cut = aborted or call.cancel_ns is not None and self.now + self.delivery_latency_ns > call.cancel_ns
        self._done.append((call_id, rec.first_sched_ns, rec.cached_tokens, rec.num_preemptions,
                           # packed here: smaller to ship, and main need not (it cuts a cancelled call's, so not those)
                           rec.token_times if cut else pack_times(rec.token_times), aborted))
        del self._calls[call_id], self._records[call_id], self._call_engine[call_id]
        self._ended(call_id)
        rid = self._engine_request_id(call_id, eng)
        eng.ctx.output_ids.pop(rid, None)
        eng.ctx.recorded.discard(rid)


def _serve(conn, build, ids, make_shard) -> None:
    """A worker process: builds its engines and answers main until "fin". Called by: start_workers."""
    try:
        engines = build(ids)
        set_gpu_floor(engines)
        shard = make_shard(engines)
        install_step_log_clock(shard)
        while True:
            msg = conn.recv()
            if msg[0] != "fin":
                conn.send(shard.handle(msg))
                continue
            for e in engines:
                log = getattr(e.core.scheduler, "_log", None)
                if log is not None:
                    log.flush()  # a forked process does not run atexit
            costs = {id(e.ctx.cost): (e.engine_id, e.ctx.cost) for e in engines}  # one per --engine-group
            beyond = [(eid, c.steps_beyond_profile) for eid, c in costs.values() if hasattr(c, "steps_beyond_profile")]
            conn.send([(e.engine_id, e.steps, e.sched_cpu_s, e.step_log,
                        e.ctx.offload.job_ns if e.ctx.offload is not None else None) for e in engines]
                      + [beyond, (shard.dp_rounds, shard.dp_dummy_forwards)])
            return
    except BaseException as e:  # noqa: BLE001 - main re-raises it
        try:
            conn.send(("err", e))
        except Exception:
            conn.send(("err", RuntimeError(traceback.format_exc())))


def start_workers(coord, shares, make_shard) -> None:
    """Fork a worker per list of engine ids in ``shares``. Called by: ParallelCoordinator, PDCoordinator."""
    ctx = mp.get_context("fork")
    coord._beyond0 = {id(e.ctx.cost): getattr(e.ctx.cost, "steps_beyond_profile", 0) for e in coord._engine_by_id.values()}
    coord._conns, coord._procs = [], []
    gc.freeze()  # the workers share the built engines copy-on-write
    for ids in shares:
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_serve, args=(child, coord._build, ids, make_shard), daemon=True)
        p.start()
        child.close()
        coord._conns.append(parent)
        coord._procs.append(p)


def stop_workers(coord, collect: bool) -> list:
    """End the workers and, with ``collect``, take their engines' counts into main's stand-ins. Returns each worker's
    (DP rounds, dummy forwards). Called by: ParallelCoordinator, PDCoordinator."""
    dps = []
    if collect:
        for conn in coord._conns:
            conn.send(("fin",))
        by_id = coord._engine_by_id
        for conn in coord._conns:
            *rows, extra, dp = receive(conn)
            dps.append(dp)
            for eid, steps, cpu, log, jobs in rows:
                e = by_id[eid]
                e.steps, e.sched_cpu_s = steps, cpu
                if log is not None:
                    e.step_log = log
                if jobs is not None:
                    e.ctx.offload = SimpleNamespace(job_ns=jobs)
            for eid, n in extra:  # each worker counts from the value it inherited
                cost = by_id[eid].ctx.cost
                cost.steps_beyond_profile += n - coord._beyond0[id(cost)]
    for p in coord._procs:
        p.join(5) if collect else p.terminate()
    return dps


def receive(conn):
    """A worker's next message; raises what went wrong in it. Called by: stop_workers and the coordinators."""
    msg = conn.recv()
    if isinstance(msg, tuple) and msg and msg[0] == "err":
        raise msg[1]
    return msg


class ParallelCoordinator(Coordinator):
    def __init__(self, *args, workers: int, build, **kw) -> None:
        super().__init__(*args, **kw)
        self.workload.defer_filler = True
        self._build = build  # ids -> the engines of that worker, built in it
        # a DP group's ranks step in lockstep rounds, so they stay together (the run has one group)
        # and engines that share a memory pool stay with it
        together = max((t.shared_by for e in self.engines for t in e.spec.kv_offload_tiers), default=1)
        self.workers = 1 if self.dp_group else min(workers, -(-len(self.engines) // together))
        self.needs = getattr(self.router, "needs", "engines")
        self._state = self.needs in ("engines", "load")  # the router reads the engines' state
        self._ctx = (0, 0, 0, 0)  # the instant being applied: what a pushed event is keyed by
        self._owner = {e.engine_id: e.engine_id // together % self.workers for e in self.engines}
        self._out: list[list] = [[] for _ in range(self.workers)]  # calls to ship, per worker
        self._outmin = INF
        self._next_event = [INF] * self.workers  # each worker's next queued event
        self._load = defaultdict(int)
        self._unsent = defaultdict(int)
        self._sessions_in_flight = 0
        self._pending = False  # a window is out whose answer main has not read
        self._limit = INF  # main may apply queue events before this
        self._wb = [INF] * self.workers  # each worker's bound (``_Shard.bound``) as of its last answer
        self._fin = [INF] * self.workers  # the same for ``finish=True``, and for calls not yet sent to a worker:
        self._kinds = list({id(e.spec): e for e in self.engines}.values())  # one engine per --engine-group
        self._unsent_fin = INF
        self._unsent_b = self._pend_b = INF  # the same for calls not yet sent to a worker, and sent in the window out
        self._wcall: dict[str, int] = {}  # call id -> w, from its release to its shipping
        for e in self.engines:  # what a router reads, as the workers last reported
            e.load = lambda e=e: self._load[e.engine_id] + e.admitting + self._unsent[e.engine_id]

    def _push(self, t, prio, kind, payload) -> None:
        if kind == "abort":
            return  # its worker aborts it (_Shard.ship)
        if kind == "admit":
            # A call reaching its engine after the front end: ship it with its time now, so workers can run past the
            # routing horizon by the front end's delay and need no stop at the admit. A router reading engine state
            # sees it in the worker's `queued` count, or in `_unsent` within the instant it was routed.
            eng, call = payload
            eng.admitting -= 1
            if self._state:
                self._unsent[eng.engine_id] += 1
            self._note_unsent(eng, call, t)
            self._out[self._owner[eng.engine_id]].append((t, eng.engine_id, call, self._wcall.pop(call.call_id, None)))
            self._outmin = min(self._outmin, t)
            return
        heapq.heappush(self._q, _Event(t, prio, (*self._ctx, next(self._seq)), kind, payload))

    def _note_unsent(self, eng, call, t) -> None:
        if self.needs == "load":
            self._unsent_fin = min(self._unsent_fin, t + step_floor(eng, _least_toks(call), 1, start=True), self._abort_ns(call))
            self._limit = min(self._limit, self._unsent_fin + 1)  # arrivals up to that instant see this load

    def _abort_ns(self, call) -> int:
        """When the engine hears that the call's client gave up; INF for one that waits forever."""
        return INF if call.cancel_ns is None else call.cancel_ns + self.frontend_latency_ns

    def _admit(self, eng, call) -> None:
        self._note_unsent(eng, call, self.now)
        self._out[self._owner[eng.engine_id]].append((self.now, eng.engine_id, call, self._wcall.pop(call.call_id, None)))
        self._unsent[eng.engine_id] += 1
        self._outmin = min(self._outmin, self.now)

    def _successor_wait(self, call) -> int | None:
        """How long after this call finishes (plus delivery) main can next act because of it: at once for a router
        counting calls in flight, the tool wait for a session's next call, never for the rest."""
        if self.needs == "completions" or self.max_concurrency:
            return 0
        s = self._sessions.get(call.session_id)
        return call.tool_wait_ns if s is not None and s.next_index < len(s.sub_requests) else None

    def _release(self, call, exact: bool = True) -> None:
        w = self._successor_wait(call)
        if w is not None:
            delay = self.frontend_latency_ns + int(self.frontend_ns_per_token * len(call.prompt_ids))
            b = self.now + delay + min(step_floor(e, _least_toks(call)) for e in self._kinds) + w
            limits = [x for x in (call.cancel_after_ns, self.request_timeout_ns) if x is not None]
            if limits:
                b = min(b, self.now + min(limits) + self.frontend_latency_ns - self.delivery_latency_ns + 1)
            self._wcall[call.call_id] = w
            self._unsent_b = min(self._unsent_b, b)
            self._limit = min(self._limit, b + self.delivery_latency_ns)
        if call.session_id is not None:
            # shortcut: with no delivery latency a session's next call can follow a completion at the same instant,
            # which only the single-process loop orders; lift by syncing workers at every completion then.
            if self.delivery_latency_ns == 0:
                raise ValueError("--workers > 1 needs --delivery-latency-ms > 0 for sessions")
            self._sessions_in_flight += 1
        super()._release(call, exact)

    def _finish(self, call_id, rec, eng, aborted: bool = False) -> None:
        if self._calls[call_id].session_id is not None:
            self._sessions_in_flight -= 1
        super()._finish(call_id, rec, eng, aborted)

    def _apply_main_events(self, before: int) -> None:
        while self._q and self._q[0].t < min(before, self._limit):
            ev = heapq.heappop(self._q)
            self.now = ev.t
            self._ctx = (ev.t, 0, 0, 0)
            self._on_arrival(ev)

    def _advance(self, until: int) -> None:
        self._send(until)
        self._collect()

    def _send(self, until: int) -> None:
        """Workers run every instant before `until`."""
        if self._pending:
            self._collect()  # not two windows ahead: main would block sending while a worker blocks replying
        for conn, out in zip(self._conns, self._out):
            conn.send(("adv", until, out, self.needs))
        self._pend_b, self._unsent_b = self._unsent_b, INF
        self._out = [[] for _ in range(self.workers)]
        self._unsent.clear()
        self._unsent_fin = INF
        self._outmin = INF
        self._pending = True

    def _collect(self) -> None:
        """What the workers did in the window sent last; its landings are applied here, in the single-process order."""
        self._pending = False
        self._pend_b = INF
        landings, changes = [], []
        for i, conn in enumerate(self._conns):
            lands, loads, self._next_event[i], self._wb[i], self._fin[i] = receive(conn)
            landings += lands
            changes += loads
        landings.sort(key=lambda land: land[:4])
        if self._state:
            self._landings = deque(landings)
            self._changes = deque(sorted(changes, key=lambda change: change[0]))
            return  # _replay applies them
        for land in landings:
            self._land(land)

    def _land(self, landing: tuple) -> None:
        """Called by: _collect, _replay."""
        t, phase, at, eid, events, firsts, done = landing
        self.now, self._ctx = t, (t, phase, at, eid)
        if events:
            self.router.observe(eid, events)
        for cid in firsts:
            self.router.first_token(self._calls[cid], t)
        for cid, first_sched, cached, preempted, times, aborted in done:
            rec = self._records[cid]
            rec.first_sched_ns, rec.cached_tokens, rec.num_preemptions = first_sched, cached, preempted
            rec.token_times = times
            self._finish(cid, rec, self._call_engine[cid], aborted)

    def _replay(self, until: int) -> None:
        """Main's events up to and including ``until``, each with what the engines had done before its instant. The workers
        have done every instant before ``until``, and nothing routed here reaches an engine earlier. Called by: _loop."""
        landings, changes, q = self._landings, self._changes, self._q
        while True:
            t = q[0].t if q and q[0].t <= until else INF
            if landings and landings[0][0] < t:
                self._land(landings.popleft())  # may queue an event before t, so the loads wait
                continue
            while changes and changes[0][0] < t:
                _, eid, n = changes.popleft()
                self._load[eid] = n
            if t < INF:
                if t >= self._limit:
                    raise RuntimeError(f"a call routed at {self.now} can matter at {self._limit}, before the workers' {until}: run with --workers 1")
                ev = heapq.heappop(q)
                self.now, self._ctx = t, (t, 0, 0, 0)
                self._on_arrival(ev)
            else:
                return

    def _bound(self) -> int:
        """Before this, nothing a call still out there does can reach the router or the queue."""
        b = min(min(self._wb), self._unsent_b, self._pend_b)
        return INF if b >= INF else b + self.delivery_latency_ns

    def _loop(self) -> None:
        delivery = self.delivery_latency_ns
        if self.max_concurrency and not delivery:
            raise ValueError("--workers > 1 with --max-concurrency needs --delivery-latency-ms > 0")
        if self.needs == "completions" and not delivery:
            # shortcut: a router counting calls in flight needs a delivery latency to know how far it may run ahead.
            raise ValueError(f"--workers > 1 with --router {type(self.router).__name__} needs --delivery-latency-ms > 0")
        horizon = 0
        while True:
            # Without sessions and with a router that reads nothing back, no answer changes what main does next until
            # the end: main routes the next window while the workers run this one.
            lazy = self.needs == "none" and not self._sessions_in_flight and not self.max_concurrency
            if self._pending and not lazy:
                self._collect()
            main_next = self._q[0].t if self._q else INF
            first = min(main_next, self._outmin) if self._pending else min(main_next, min(self._next_event), self._outmin)
            if first >= INF:
                if self._pending:
                    self._collect()
                    continue
                return
            horizon = max(horizon, first)
            bound = self._bound()
            if self._state:
                if self.needs == "load":
                    # nothing finishes before `fin`, so every load main reads until then is the one it has
                    before = min(bound, min(min(self._fin), self._unsent_fin) + 1)
                    if main_next < before:
                        self._limit = INF
                        self._apply_main_events(before)
                        continue
                until = min(main_next, bound)  # no call is routed before this
                until = INF if until >= INF else until + self.frontend_latency_ns
                self._limit = INF
                self._advance(until)
                self._replay(until)
                horizon = until
                continue
            until = INF if main_next >= INF and bound >= INF else horizon + WINDOW_NS
            self._limit = min(until, bound)
            self._apply_main_events(INF)
            # a call routed at or after the limit reaches its engine at least `front` later
            until = self._limit if self._limit >= INF else self._limit + self.frontend_latency_ns
            (self._send if lazy else self._advance)(until)
            horizon = until

    def _start(self) -> None:
        kv = hasattr(self.router, "first_token")
        delivery, front = self.delivery_latency_ns, self.frontend_latency_ns
        start_workers(self, [[e.engine_id for e in self.engines if self._owner[e.engine_id] == i] for i in range(self.workers)],
                      lambda engines: _Shard(engines, delivery, kv, front))

    def _stop(self, collect: bool) -> None:
        extra = stop_workers(self, collect)
        if collect and any(e.spec.data_parallel_size > 1 for e in self.engines):  # a DP group is in one worker
            self.dp_rounds, self.dp_dummy_forwards = extra[-1]

    def run(self):
        t0 = time.perf_counter()
        self._start()
        try:
            self._pull_entry()
            self._loop()
        except BaseException:
            self._stop(False)
            raise
        self._stop(True)
        if self._records:
            raise RuntimeError(f"{len(self._records)} calls never finished (e.g. {next(iter(self._records))})")
        self.wall_s = time.perf_counter() - t0
        return self.recorder
