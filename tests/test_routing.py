import itertools

import numpy as np
import pytest

from src import routing as rt
from src.layout import Warehouse, WarehouseConfig


@pytest.fixture
def wh():
    # 4 aisles x 20 slots (10 positions/side, 1 m) ; pitch 5 m; front_y=-1, back_y=11 (Lc=12)
    # depot at x=7.5, y=-3 (depot_offset=2 below the front cross-aisle centre-line)
    return Warehouse(WarehouseConfig(n_aisles=4, slots_per_aisle=20, slot_spacing=1.0, aisle_width=3.0,
                                     rack_depth=1.0, depot_offset=2.0, cross_aisle_width=2.0))


def slot(wh, aisle, pos, side=0):
    return aisle * wh.cfg.slots_per_aisle + 2 * pos + side


def test_empty_route_is_zero(wh):
    for f in (rt.s_shape, rt.largest_gap, rt.optimal):
        assert f(wh, []) == 0.0


def test_single_aisle_is_out_and_back(wh):
    s = [slot(wh, 1, 3), slot(wh, 1, 7, side=1)]  # aisle 1 (x=5), y=3.5 and 7.5
    # depot<->front 2*2 = 4, horizontal |7.5-5|*2 = 5, in-aisle 2*(7.5 - (-1)) = 17  => 26
    assert rt.s_shape(wh, s) == pytest.approx(26.0)
    assert rt.largest_gap(wh, s) == pytest.approx(26.0)
    assert rt.optimal(wh, s) == pytest.approx(26.0)


def test_s_shape_two_aisles_even(wh):
    s = [slot(wh, 0, 0), slot(wh, 3, 0)]  # x=0 and x=15, both near the front (y=0.5)
    # vertical 2*2 + horizontal (7.5 + 15 + 7.5) + 2 full traversals of 12 = 4 + 30 + 24 = 58
    assert rt.s_shape(wh, s) == pytest.approx(58.0)
    # largest gap: both are end aisles -> traversed too
    assert rt.largest_gap(wh, s) == pytest.approx(58.0)
    # optimal walks out and back along the front: 4 + 30 + 2*1.5*2 = 40
    assert rt.optimal(wh, s) == pytest.approx(40.0)


def test_s_shape_three_aisles_odd_return_aisle(wh):
    s = [slot(wh, 0, 9), slot(wh, 1, 5), slot(wh, 2, 1)]  # y = 9.5, 5.5, 1.5
    # horizontal 2*(10-0)=20 ; vertical depot 4 ; two traversals 24 ; return aisle = cheaper end:
    # aisle 2 ymax 1.5 -> 2*(1.5+1) = 5  => 53
    assert rt.s_shape(wh, s) == pytest.approx(53.0)


def test_largest_gap_middle_aisle(wh):
    # middle aisle 1 with picks at y=0.5 and y=9.5: gaps 1.5, 9, 1.5 -> largest 9; cost 2*(12-9)=6
    s = [slot(wh, 0, 0), slot(wh, 1, 0), slot(wh, 1, 9), slot(wh, 2, 0)]
    # base: 4 + 2*(10-0) = 24 ; end aisles 2*12 = 24 ; middle 6 => 54
    assert rt.largest_gap(wh, s) == pytest.approx(54.0)


def test_paths_match_distances(wh):
    rng = np.random.default_rng(1)
    for _ in range(200):
        s = rng.choice(wh.cfg.n_slots, size=rng.integers(1, 15), replace=False)
        assert rt.path_length(rt.s_shape_path(wh, s)) == pytest.approx(rt.s_shape(wh, s))
        L, info = rt.optimal(wh, s, return_tour=True)
        assert rt.path_length(rt.tour_path(wh, info)) == pytest.approx(L)


def test_optimal_never_worse_than_heuristics(wh):
    rng = np.random.default_rng(2)
    for _ in range(200):
        s = rng.choice(wh.cfg.n_slots, size=rng.integers(1, 12), replace=False)
        opt = rt.optimal(wh, s)
        assert opt <= rt.s_shape(wh, s) + 1e-9
        assert opt <= rt.largest_gap(wh, s) + 1e-9


def test_heuristics_visit_every_aisle_at_least_lower_bound(wh):
    # any route must at least reach the deepest stop and the extreme aisles
    rng = np.random.default_rng(3)
    for _ in range(100):
        s = rng.choice(wh.cfg.n_slots, size=rng.integers(1, 12), replace=False)
        x = wh.slot_x[s]
        lb = 2 * (wh.front_y - wh.depot_y) + rt._horizontal(wh, x.min(), x.max())
        for f in (rt.s_shape, rt.largest_gap, rt.optimal):
            assert f(wh, s) >= lb - 1e-9


def test_held_karp_matches_brute_force():
    rng = np.random.default_rng(4)
    for _ in range(20):
        n = rng.integers(2, 8)
        P = rng.random((n, 2)) * 10
        D = np.abs(P[:, None, :] - P[None, :, :]).sum(-1)
        L, tour = rt.held_karp(D)
        best = min(sum(D[a, b] for a, b in zip((0,) + p, p + (0,)))
                   for p in itertools.permutations(range(1, n)))
        assert L == pytest.approx(best)
        assert sorted(tour[:-1]) == list(range(n)) and tour[0] == tour[-1] == 0


def test_ortools_close_to_exact(wh):
    rng = np.random.default_rng(5)
    for _ in range(5):
        s = rng.choice(wh.cfg.n_slots, size=11, replace=False)
        exact = rt.optimal(wh, s)
        xs, ys = rt._stop_xy(wh, s)
        L, _ = rt.ortools_tsp(rt._dist_matrix(wh, xs, ys), time_limit=0.5)
        assert L >= exact - 1e-6
        assert L <= exact * 1.02


def test_return_routing_without_back_aisle():
    wh = Warehouse(WarehouseConfig(n_aisles=3, slots_per_aisle=10, back_cross_aisle=False))
    s = [0, 10, 28]
    assert rt.s_shape(wh, s) == pytest.approx(rt.return_routing(wh, s))
    assert rt.optimal(wh, s) <= rt.s_shape(wh, s) + 1e-9
