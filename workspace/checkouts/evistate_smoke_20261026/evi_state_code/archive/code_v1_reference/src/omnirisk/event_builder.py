"""request -> event aggregation, truncation and deterministic capping (report §4.2)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from datetime import timedelta
from typing import TypeVar

from .config import DataConfig
from .ledger import day_of
from .schema import Event, IdSource, Request

T = TypeVar("T")

_FAILURE_RESULTS = frozenset({"fail", "failed", "error", "reject", "rejected"})


def sessionize(requests: Sequence[Request], gap_minutes: float) -> list[tuple[str, IdSource, list[Request]]]:
    """Group requests into events; requests without event_id are split on (user, scene, object) gaps."""
    upstream: dict[str, list[Request]] = defaultdict(list)
    orphan: dict[tuple[str, str, str], list[Request]] = defaultdict(list)
    for r in requests:
        if r.event_id is not None:
            upstream[r.event_id].append(r)
        else:
            orphan[(r.user_id, r.scene, r.object_id)].append(r)

    out = [(eid, IdSource.UPSTREAM, sorted(rs, key=_req_key)) for eid, rs in upstream.items()]
    gap = timedelta(minutes=gap_minutes)
    for (user, scene, obj), rs in orphan.items():
        rs = sorted(rs, key=_req_key)
        session = [rs[0]]
        for prev, cur in zip(rs, rs[1:]):
            if cur.request_time - prev.request_time > gap:
                out.append((_synthetic_id(user, scene, obj, session[0]), IdSource.SESSIONIZED, session))
                session = []
            session.append(cur)
        out.append((_synthetic_id(user, scene, obj, session[0]), IdSource.SESSIONIZED, session))
    return out


def _req_key(r: Request):
    return (r.request_time, r.request_id)


def _synthetic_id(user: str, scene: str, obj: str, first: Request) -> str:
    return f"sess:{user}:{scene}:{obj}:{first.request_id}"


def select_requests(requests: Sequence[Request], max_n: int, head: int, tail: int, mid: int) -> list[Request]:
    """Keep earliest `head`, latest `tail`, and `mid` time-stratified requests from the middle."""
    if len(requests) <= max_n:
        return list(requests)
    middle = requests[head : len(requests) - tail]
    picked = [middle[int((i + 0.5) * len(middle) / mid)] for i in range(mid)]
    return [*requests[:head], *picked, *requests[len(requests) - tail :]]


def request_stats(requests: Sequence[Request]) -> dict[str, float]:
    n = len(requests)
    results = [r.result for r in requests]
    transitions = sum(a != b for a, b in zip(results, results[1:]))
    fail_to_success = sum(a in _FAILURE_RESULTS and b not in _FAILURE_RESULTS for a, b in zip(results, results[1:]))
    return {
        "request_count": float(n),
        "duration_seconds": (requests[-1].request_time - requests[0].request_time).total_seconds(),
        "error_rate": sum(r.error_code is not None for r in requests) / n,
        "result_transitions": float(transitions),
        "fail_to_success": float(fail_to_success),
    }


def build_events(requests: Sequence[Request], cfg: DataConfig) -> list[Event]:
    """Sessionize, cut each event at business-day cutoffs, truncate requests, compute stats on all requests."""
    events = []
    for event_id, id_source, reqs in sessionize(requests, cfg.session_gap_minutes):
        by_day: dict = defaultdict(list)
        for r in reqs:
            by_day[day_of(r.available_time, cfg)].append(r)
        for day, chunk in sorted(by_day.items()):
            kept = select_requests(
                chunk, cfg.max_requests_per_event, cfg.request_head, cfg.request_tail, cfg.request_mid
            )
            first = chunk[0]
            events.append(
                Event(
                    event_id=f"{event_id}@{day.isoformat()}",
                    user_id=first.user_id,
                    event_type_code=first.event_type_code or first.scene,
                    event_name=first.event_name or first.scene,
                    start_time=first.request_time,
                    end_time=chunk[-1].request_time,
                    available_time=max(r.available_time for r in chunk),
                    id_source=id_source,
                    requests=tuple(kept),
                    stats=request_stats(chunk),
                )
            )
    return events


def cap_items(
    items: Sequence[T],
    max_n: int,
    time_key: Callable[[T], object],
    stratum_key: Callable[[T], Hashable],
) -> list[T]:
    """Deterministic recent-first, stratum-round-robin sampling. Never looks at labels."""
    if len(items) <= max_n:
        return list(items)
    strata: dict[Hashable, list[T]] = defaultdict(list)
    for it in items:
        strata[stratum_key(it)].append(it)
    queues = [sorted(v, key=time_key, reverse=True) for v in strata.values()]
    queues.sort(key=lambda q: (time_key(q[0]), repr(stratum_key(q[0]))), reverse=True)
    picked: list[T] = []
    depth = 0
    while len(picked) < max_n:
        for q in queues:
            if depth < len(q):
                picked.append(q[depth])
                if len(picked) == max_n:
                    break
        depth += 1
    return sorted(picked, key=time_key)
