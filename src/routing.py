"""Picker routing in a parallel-aisle warehouse with a front and a back cross-aisle.

All routes start and end at the depot. Input is a collection of slot ids (duplicates and
opposite-face slots at the same depth collapse into one stop).

* ``s_shape``      - traversal: every aisle containing a pick is walked end to end; with an odd
                     number of aisles the last one is entered and left from the front. Both
                     sweep directions are evaluated and the shorter is used.
* ``largest_gap``  - Hall (1993): leftmost and rightmost pick aisles are traversed; in every
                     other aisle the picker enters from the front and/or the back and never walks
                     the largest gap between adjacent stops (including the aisle ends).
* ``optimal``      - shortest closed tour over the stops using exact aisle-walking distances:
                     exact Held-Karp DP up to ``exact_max`` stops, otherwise OR-Tools with guided
                     local search under a time limit (near-optimal, not proven optimal).

If the layout has no back cross-aisle, the heuristics fall back to *return* routing
(enter and leave every aisle from the front).
"""
from __future__ import annotations

import numpy as np

from .layout import Warehouse


def _stops(wh: Warehouse, slots):
    slots = np.asarray(slots, dtype=int)
    a = wh.slot_aisle[slots]
    y = wh.slot_y[slots]
    key = np.unique(a.astype(np.int64) * 1_000_000 + np.round(y * 1000).astype(np.int64))
    return (key // 1_000_000).astype(int), (key % 1_000_000) / 1000.0   # sorted by aisle, then y


def _horizontal(wh: Warehouse, xl: float, xr: float) -> float:
    xd = wh.depot_x
    return abs(xd - xl) + (xr - xl) + abs(xr - xd)


def return_routing(wh: Warehouse, slots) -> float:
    if len(slots) == 0:
        return 0.0
    a, y = _stops(wh, slots)
    ua, idx = np.unique(a, return_index=True)
    ymax = np.maximum.reduceat(y, idx)
    x = ua * wh.cfg.aisle_pitch
    return float(2 * (wh.front_y - wh.depot_y) + _horizontal(wh, x[0], x[-1]) + 2 * (ymax - wh.front_y).sum())


def s_shape(wh: Warehouse, slots) -> float:
    if len(slots) == 0:
        return 0.0
    if not wh.cfg.back_cross_aisle:
        return return_routing(wh, slots)
    a, y = _stops(wh, slots)
    ua, idx = np.unique(a, return_index=True)
    ymax = np.maximum.reduceat(y, idx)
    m = len(ua)
    F, Lc = wh.front_y, wh.back_y - wh.front_y
    x = ua * wh.cfg.aisle_pitch
    base = 2 * (wh.front_y - wh.depot_y) + _horizontal(wh, x[0], x[-1])
    if m == 1:
        return float(base + 2 * (ymax[0] - F))
    if m % 2 == 0:
        return float(base + m * Lc)
    # odd: one end aisle is a return aisle; pick the cheaper end (sweep direction)
    ret = min(ymax[0], ymax[-1])
    return float(base + (m - 1) * Lc + 2 * (ret - F))


def largest_gap(wh: Warehouse, slots) -> float:
    if len(slots) == 0:
        return 0.0
    if not wh.cfg.back_cross_aisle:
        return return_routing(wh, slots)
    a, y = _stops(wh, slots)
    ua, idx = np.unique(a, return_index=True)
    m = len(ua)
    F, B = wh.front_y, wh.back_y
    Lc = B - F
    x = ua * wh.cfg.aisle_pitch
    base = 2 * (wh.front_y - wh.depot_y) + _horizontal(wh, x[0], x[-1])
    if m == 1:
        return float(base + 2 * (y.max() - F))
    total = base + 2 * Lc  # leftmost and rightmost aisles traversed
    bounds = list(idx[1:]) + [len(y)]
    for k in range(1, m - 1):
        ys = y[idx[k]:bounds[k]]
        gaps = np.diff(np.concatenate([[F], ys, [B]]))
        total += 2 * (Lc - gaps.max())
    return float(total)


# --------------------------------------------------------------------------- optimal (TSP)
def _stop_xy(wh: Warehouse, slots):
    a, y = _stops(wh, slots)
    xs = np.concatenate([[wh.depot_x], a * wh.cfg.aisle_pitch])
    ys = np.concatenate([[wh.depot_y], y])
    return xs, ys


def _dist_matrix(wh, xs, ys):
    return wh.point_distance(xs[:, None], ys[:, None], xs[None, :], ys[None, :])


def held_karp(D: np.ndarray) -> tuple[float, list[int]]:
    """Exact TSP on a small symmetric matrix (node 0 = depot). Returns (length, tour)."""
    n = len(D)
    if n <= 2:
        return float(2 * D[0, 1]) if n == 2 else 0.0, list(range(n)) + [0]
    k = n - 1                         # customers 1..k mapped to bits 0..k-1
    full = 1 << k
    dp = np.full((full, k), np.inf)
    parent = np.full((full, k), -1, dtype=int)
    for j in range(k):
        dp[1 << j, j] = D[0, j + 1]
    Dc = D[1:, 1:]
    for mask in range(1, full):
        row = dp[mask]
        if not np.isfinite(row).any():
            continue
        for j in range(k):
            if mask & (1 << j):
                continue
            cand = row + Dc[:, j]
            i = int(np.argmin(cand))
            nm = mask | (1 << j)
            if cand[i] < dp[nm, j]:
                dp[nm, j] = cand[i]
                parent[nm, j] = i
    last = dp[full - 1] + D[1:, 0]
    j = int(np.argmin(last))
    length = float(last[j])
    tour, mask = [], full - 1
    while j >= 0:
        tour.append(j + 1)
        pj = parent[mask, j]
        mask ^= 1 << j
        j = pj
    return length, [0] + tour[::-1] + [0]


def ortools_tsp(D: np.ndarray, time_limit: float = 1.0) -> tuple[float, list[int]]:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n = len(D)
    scale = 100  # centimetres as integers
    Di = np.round(D * scale).astype(np.int64)
    mgr = pywrapcp.RoutingIndexManager(n, 1, 0)
    r = pywrapcp.RoutingModel(mgr)
    cb = r.RegisterTransitCallback(lambda i, j: int(Di[mgr.IndexToNode(i), mgr.IndexToNode(j)]))
    r.SetArcCostEvaluatorOfAllVehicles(cb)
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromMilliseconds(int(time_limit * 1000))
    sol = r.SolveWithParameters(p)
    idx, tour = r.Start(0), []
    while not r.IsEnd(idx):
        tour.append(mgr.IndexToNode(idx))
        idx = sol.Value(r.NextVar(idx))
    tour.append(0)
    length = float(sum(D[tour[i], tour[i + 1]] for i in range(len(tour) - 1)))
    return length, tour


def optimal(wh: Warehouse, slots, exact_max: int = 12, time_limit: float = 1.0, return_tour: bool = False):
    if len(slots) == 0:
        return (0.0, None) if return_tour else 0.0
    xs, ys = _stop_xy(wh, slots)
    D = _dist_matrix(wh, xs, ys)
    if len(D) - 1 <= exact_max:
        length, tour = held_karp(D)
        method = "exact"
    else:
        length, tour = ortools_tsp(D, time_limit)
        method = "ortools"
    if return_tour:
        return length, {"tour": tour, "xs": xs, "ys": ys, "method": method}
    return length


ROUTERS = {"s_shape": s_shape, "largest_gap": largest_gap, "optimal": optimal}


# --------------------------------------------------------------------------- route geometry (plots)
def leg_polyline(wh: Warehouse, p, q):
    """Walkable polyline between two points on aisle centre-lines (or the depot)."""
    (x1, y1), (x2, y2) = p, q
    if np.isclose(x1, x2):
        return [p, q]
    F = wh.front_y
    via_front = abs(y1 - F) + abs(x1 - x2) + abs(y2 - F)
    yc = F
    if wh.cfg.back_cross_aisle and y1 >= F and y2 >= F:
        B = wh.back_y
        if abs(B - y1) + abs(x1 - x2) + abs(B - y2) < via_front:
            yc = B
    return [p, (x1, yc), (x2, yc), q]


def s_shape_path(wh: Warehouse, slots):
    """Waypoints of the S-shape route (for plotting). Uses the same direction rule as s_shape."""
    a, y = _stops(wh, slots)
    ua, idx = np.unique(a, return_index=True)
    ymax = np.maximum.reduceat(y, idx)
    x = ua * wh.cfg.aisle_pitch
    F, B = wh.front_y, wh.back_y
    m = len(ua)
    order = list(range(m))
    if m % 2 == 1 and m > 1 and ymax[0] < ymax[-1]:
        order = order[::-1]   # sweep so that the cheaper end aisle is the return aisle
    pts = [(wh.depot_x, wh.depot_y), (wh.depot_x, F)]
    at_front = True
    for n_, k in enumerate(order):
        xk = x[k]
        pts.append((xk, F if at_front else B))
        last_odd = (n_ == m - 1) and (m % 2 == 1)
        if last_odd:
            pts += [(xk, ymax[k]), (xk, F)]
        else:
            pts.append((xk, B if at_front else F))
            at_front = not at_front
    pts += [(wh.depot_x, F), (wh.depot_x, wh.depot_y)]
    return pts


def tour_path(wh: Warehouse, info):
    xs, ys, tour = info["xs"], info["ys"], info["tour"]
    pts = []
    for i in range(len(tour) - 1):
        leg = leg_polyline(wh, (xs[tour[i]], ys[tour[i]]), (xs[tour[i + 1]], ys[tour[i + 1]]))
        pts += leg if not pts else leg[1:]
    return pts


def path_length(pts) -> float:
    p = np.asarray(pts)
    return float(np.abs(np.diff(p, axis=0)).sum())
