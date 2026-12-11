"""Slotting (storage-assignment) strategies.

Every strategy returns ``assign``: an int array of length ``n_skus`` where
``assign[sku] = slot id``. Strategies are fitted on TRAINING orders only.

(a) random      - uniform random permutation (baseline; averaged over seeds by the caller)
(b) department  - store-like "current state": grouped by Instacart department, then aisle,
                  then product id, filled aisle by aisle from the left wall, front to back
(c) coi         - cube-per-order index. With one slot per SKU (equal cube) COI reduces to
                  pick frequency: most-picked SKU -> slot closest to the depot
(d) affinity    - co-occurrence-driven grouping of co-picked SKUs into aisle blocks while
                  keeping fast movers in the best blocks (``affinity_window_slotting``; an
                  earlier agglomerative design, ``affinity_slotting``, is kept for the record:
                  it lost to its own no-clustering control on validation)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .layout import Warehouse


def _check(wh: Warehouse, n_skus: int):
    if wh.cfg.n_slots < n_skus:
        raise ValueError(f"warehouse has {wh.cfg.n_slots} slots but {n_skus} SKUs need one each")


def pick_frequency(orders: list[np.ndarray], n_skus: int) -> np.ndarray:
    """Number of orders containing each SKU (= picks, since a SKU appears once per order)."""
    if not orders:
        return np.zeros(n_skus)
    return np.bincount(np.concatenate(orders), minlength=n_skus).astype(float)


# ---------------------------------------------------------------- (a) random
def random_slotting(n_skus: int, wh: Warehouse, seed: int) -> np.ndarray:
    _check(wh, n_skus)
    rng = np.random.default_rng(seed)
    return rng.permutation(wh.cfg.n_slots)[:n_skus]


# ---------------------------------------------------------------- (b) department
def department_slotting(skus: pd.DataFrame, wh: Warehouse, dept_order=None) -> np.ndarray:
    """Store-like layout. ``dept_order``: optional sequence of department ids (default: by id)."""
    n = len(skus)
    _check(wh, n)
    s = skus[["sku", "department_id", "aisle_id", "product_id"]].copy()
    if dept_order is not None:
        rank = {d: i for i, d in enumerate(dept_order)}
        s["drank"] = s.department_id.map(rank)
    else:
        s["drank"] = s.department_id
    s = s.sort_values(["drank", "aisle_id", "product_id"])
    assign = np.empty(n, dtype=int)
    # slot ids run aisle by aisle, front to back, alternating left/right face: a shopper's walk
    assign[s.sku.to_numpy()] = np.arange(n)
    return assign


# ---------------------------------------------------------------- (c) COI / ABC
def coi_slotting(freq: np.ndarray, wh: Warehouse) -> np.ndarray:
    n = len(freq)
    _check(wh, n)
    sku_rank = np.lexsort((np.arange(n), -freq))          # most picked first, tie -> sku id
    best_slots = wh.slots_by_depot_distance()[:n]
    assign = np.empty(n, dtype=int)
    assign[sku_rank] = best_slots
    return assign


def abc_classes(freq: np.ndarray, a: float = 0.8, b: float = 0.95) -> np.ndarray:
    """Classic ABC labels by cumulative pick share (A: first 80% of picks, B: next 15%, C: rest)."""
    order = np.argsort(-freq, kind="stable")
    cum = np.cumsum(freq[order]) / freq.sum()
    lab = np.where(cum <= a, "A", np.where(cum <= b, "B", "C"))
    out = np.empty(len(freq), dtype="<U1")
    out[order] = lab
    return out


# ---------------------------------------------------------------- (d) affinity
def cooccurrence(orders: list[np.ndarray], n_skus: int) -> np.ndarray:
    """Dense n x n matrix: C[i, j] = number of training orders containing both i and j (diag = freq)."""
    rows = np.repeat(np.arange(len(orders)), [len(o) for o in orders])
    cols = np.concatenate(orders)
    X = sparse.csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(orders), n_skus))
    return (X.T @ X).toarray()


def capped_agglomerative(C: np.ndarray, cap: int) -> list[np.ndarray]:
    """Greedy average-linkage clustering on co-occurrence with a maximum cluster size.

    Cluster similarity = (co-occurrences between A and B) / sqrt(picks_A * picks_B),
    i.e. a cosine similarity at cluster level. Repeatedly merges the most similar pair whose
    combined size <= cap; stops when no pair with positive similarity can merge.
    Deterministic (ties -> lowest flat index). Only the merged cluster's row is recomputed."""
    n = len(C)
    members = [[i] for i in range(n)]
    if cap <= 1:
        return [np.array(m) for m in members]
    f = np.diag(C).astype(float).copy()
    W = C.astype(float).copy()
    np.fill_diagonal(W, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(np.outer(f, f) > 0, W / np.sqrt(np.outer(f, f)), 0.0)
    S[S <= 0] = -np.inf
    np.fill_diagonal(S, -np.inf)
    size = np.ones(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    while True:
        # mask pairs that would exceed the cap
        too_big = (size[:, None] + size[None, :]) > cap
        k = int(np.argmax(np.where(too_big, -np.inf, S)))
        i, j = divmod(k, n)
        if not np.isfinite(S[i, j]) or too_big[i, j]:
            break
        a, b = min(i, j), max(i, j)
        W[a] += W[b]
        W[:, a] = W[a]
        W[a, a] = 0
        W[b] = 0
        W[:, b] = 0
        f[a] += f[b]
        f[b] = 0
        size[a] += size[b]
        size[b] = 0
        alive[b] = False
        members[a] += members[b]
        members[b] = []
        with np.errstate(divide="ignore", invalid="ignore"):
            row = np.where(alive & (f > 0), W[a] / np.sqrt(f[a] * f), -np.inf)
        row[row <= 0] = -np.inf
        row[a] = -np.inf
        S[a] = row
        S[:, a] = row
        S[b] = -np.inf
        S[:, b] = -np.inf
    return [np.array(sorted(m)) for m, al in zip(members, alive) if al]


def block_slot_sequence(wh: Warehouse, band: int) -> np.ndarray:
    """Slot sequence made of compact blocks: each block = ``band`` consecutive depth positions
    (both rack faces) in one aisle. Blocks are ranked by the depot distance of their nearest
    slot; inside a block, slots run front to back. band=1 approximates the COI ranking;
    band = positions per aisle gives whole-aisle blocks."""
    c = wh.cfg
    pos = (np.arange(c.n_slots) % c.slots_per_aisle) // 2
    block = wh.slot_aisle * 10_000 + pos // band
    df = pd.DataFrame({"slot": np.arange(c.n_slots), "block": block, "d": wh.depot_dist,
                       "y": wh.slot_y, "side": wh.slot_side})
    bkey = df.groupby("block").d.min().rename("bd")
    df = df.join(bkey, on="block")
    df = df.sort_values(["bd", "block", "y", "side"])
    return df.slot.to_numpy()


def affinity_slotting(orders: list[np.ndarray], wh: Warehouse, n_skus: int,
                      cluster_cap: int = 20, band: int = 10, C: np.ndarray | None = None,
                      clusters: list[np.ndarray] | None = None) -> np.ndarray:
    """(1) cluster co-picked SKUs (capped average linkage), (2) rank clusters by pick density
    (picks per SKU), (3) give clusters consecutive slots of a compact block sequence, best blocks
    first, (4) inside a cluster's slots put its fastest SKUs closest to the depot."""
    _check(wh, n_skus)
    C = cooccurrence(orders, n_skus) if C is None else C
    freq = np.diag(C).astype(float)
    if clusters is None:
        clusters = capped_agglomerative(C, cluster_cap)
    dens = np.array([freq[m].mean() for m in clusters])
    tot = np.array([freq[m].sum() for m in clusters])
    first = np.array([m.min() for m in clusters])
    order = np.lexsort((first, -tot, -dens))
    seq = block_slot_sequence(wh, band)[:n_skus]
    assign = np.empty(n_skus, dtype=int)
    p = 0
    for ci in order:
        m = clusters[ci]
        slots = seq[p:p + len(m)]
        p += len(m)
        slots = slots[np.argsort(wh.depot_dist[slots], kind="stable")]
        m_sorted = m[np.lexsort((m, -freq[m]))]
        assign[m_sorted] = slots
    return assign


def _blocks(wh: Warehouse, band: int, n: int) -> list[np.ndarray]:
    """First ``n`` slots of the block sequence, cut into their blocks (in block order)."""
    seq = block_slot_sequence(wh, band)[:n]
    pos = (seq % wh.cfg.slots_per_aisle) // 2
    key = wh.slot_aisle[seq] * 10_000 + pos // band
    cut = np.flatnonzero(np.diff(key)) + 1
    return np.split(seq, cut)


def affinity_window_slotting(orders: list[np.ndarray], wh: Warehouse, n_skus: int, band: int = 50,
                             window: float = 2.0, C: np.ndarray | None = None) -> np.ndarray:
    """Affinity slotting that keeps fast movers in front (final design).

    Blocks (``band`` depth positions x both faces of one aisle) are filled best-first. For each
    block, the candidates are the next ``ceil(window * block size)`` unassigned SKUs in pick-frequency
    order. The block is seeded with the most frequent candidate, then greedily grown with the
    candidate whose orders most often also contain a SKU already in the block:
        score(j) = sum_{i in block} C[i, j] / f[j]
    (ties -> more frequent). Inside a block the fastest SKUs get the slots nearest the depot.
    window = 1 reproduces frequency-ranked block slotting exactly (no affinity); larger windows
    trade a little frequency ordering for more co-picked SKUs sharing an aisle.
    """
    _check(wh, n_skus)
    C = cooccurrence(orders, n_skus) if C is None else C
    f = np.diag(C).astype(float)
    rank = np.lexsort((np.arange(n_skus), -f))
    free = np.ones(n_skus, dtype=bool)
    inv_f = 1.0 / np.maximum(f, 1.0)
    assign = np.empty(n_skus, dtype=int)
    for slots in _blocks(wh, band, n_skus):
        k = len(slots)
        cand = rank[free[rank]][: int(np.ceil(window * k))]
        chosen = [cand[0]]
        avail = np.ones(len(cand), dtype=bool)
        avail[0] = False
        score = C[cand[0], cand] * inv_f[cand]
        while len(chosen) < k:
            sc = np.where(avail, score, -np.inf)
            j = int(np.argmax(sc))            # first max = more frequent candidate on ties
            chosen.append(cand[j])
            avail[j] = False
            score = score + C[cand[j], cand] * inv_f[cand]
        chosen = np.array(chosen)
        free[chosen] = False
        chosen = chosen[np.lexsort((chosen, -f[chosen]))]
        assign[chosen] = slots[np.argsort(wh.depot_dist[slots], kind="stable")]
    return assign


def slot_values(assign: np.ndarray, values: np.ndarray, n_slots: int) -> np.ndarray:
    """Map per-SKU values (e.g. test picks) onto slots, for heatmaps (empty slots = 0)."""
    out = np.zeros(n_slots)
    out[assign] = values
    return out


def expected_one_way_distance(assign: np.ndarray, freq: np.ndarray, wh: Warehouse) -> float:
    """Pick-weighted mean depot->slot distance: a routing-free first look at a slotting."""
    return float((wh.depot_dist[assign] * freq).sum() / freq.sum())
