"""Order batching: which orders share one picking tour (one cart).

A *tour* is a list of order indices (plus, for oversized orders, a chunk of one order's lines).
Capacity is counted in order lines (one line = one SKU pick). Rules shared by all policies:

* Orders are grouped into pick **waves** (random, seeded, ``wave_size`` orders each). The data has
  no usable timestamps, so waves stand in for "orders released together"; batches never span waves.
* An order with more lines than the cart capacity is split into consecutive chunks of at most
  ``capacity`` lines (in slot-id order, i.e. aisle by aisle); each chunk is its own tour and is
  never combined with other orders.

Policies
* ``single`` - one order per tour (strict order picking).
* ``seed``   - seed = order touching the most aisles; then add the order that adds the fewest new
               aisles (ties: most shared aisles, then lowest index) while capacity allows.
* ``cw``     - Clarke & Wright savings (CW(i) variant): s_ij = d(i) + d(j) - d(i u j) with the
               routing method in use; pairs processed by descending saving, two batches merge
               when their combined lines fit the cart.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Tour:
    slots: np.ndarray       # slot ids to visit
    n_orders: float         # orders served (fractional for chunks of split orders)
    lines: int


def make_waves(n_orders: int, wave_size: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_orders)
    return [np.sort(perm[i:i + wave_size]) for i in range(0, n_orders, wave_size)]


def _split_oversized(slots: np.ndarray, capacity: int) -> list[Tour]:
    s = np.sort(slots)
    k = int(np.ceil(len(s) / capacity))
    return [Tour(s[i * capacity:(i + 1) * capacity], 1.0 / k, len(s[i * capacity:(i + 1) * capacity]))
            for i in range(k)]


def batch_orders(order_slots: list[np.ndarray], policy: str, capacity: int, router, wh,
                 wave_size: int = 100, seed: int = 0) -> list[Tour]:
    """order_slots[i] = slot ids of order i under the current slotting."""
    tours: list[Tour] = []
    big = [i for i, s in enumerate(order_slots) if len(s) > capacity]
    for i in big:
        tours += _split_oversized(order_slots[i], capacity)
    big = set(big)
    if policy == "single":
        tours += [Tour(np.asarray(s), 1.0, len(s)) for i, s in enumerate(order_slots) if i not in big]
        return tours
    for wave in make_waves(len(order_slots), wave_size, seed):
        ids = [int(i) for i in wave if i not in big]
        if policy == "seed":
            groups = _seed(ids, order_slots, capacity, wh)
        elif policy == "cw":
            groups = _cw(ids, order_slots, capacity, router, wh)
        else:
            raise ValueError(policy)
        for g in groups:
            s = np.concatenate([order_slots[i] for i in g])
            tours.append(Tour(s, float(len(g)), len(s)))
    return tours


def _seed(ids, order_slots, capacity, wh):
    aisles = {i: set(wh.slot_aisle[order_slots[i]].tolist()) for i in ids}
    size = {i: len(order_slots[i]) for i in ids}
    left = sorted(ids)
    groups = []
    while left:
        seed = max(left, key=lambda i: (len(aisles[i]), -i))
        g, used, cov = [seed], size[seed], set(aisles[seed])
        left.remove(seed)
        while True:
            cand = [i for i in left if used + size[i] <= capacity]
            if not cand:
                break
            best = min(cand, key=lambda i: (len(aisles[i] - cov), -len(aisles[i] & cov), i))
            g.append(best)
            used += size[best]
            cov |= aisles[best]
            left.remove(best)
        groups.append(g)
    return groups


def _cw(ids, order_slots, capacity, router, wh):
    n = len(ids)
    if n == 0:
        return []
    d = np.array([router(wh, order_slots[i]) for i in ids])
    size = np.array([len(order_slots[i]) for i in ids])
    pairs = []
    for a in range(n):
        for b in range(a + 1, n):
            if size[a] + size[b] > capacity:
                continue
            s = d[a] + d[b] - router(wh, np.concatenate([order_slots[ids[a]], order_slots[ids[b]]]))
            if s > 1e-9:
                pairs.append((-s, a, b))
    pairs.sort()
    batch_of = list(range(n))
    members = {k: [k] for k in range(n)}
    load = {k: int(size[k]) for k in range(n)}
    for _, a, b in pairs:
        ba, bb = batch_of[a], batch_of[b]
        if ba == bb or load[ba] + load[bb] > capacity:
            continue
        keep, drop = min(ba, bb), max(ba, bb)
        for m in members[drop]:
            batch_of[m] = keep
        members[keep] += members.pop(drop)
        load[keep] += load.pop(drop)
    return [[ids[k] for k in sorted(m)] for _, m in sorted(members.items())]
