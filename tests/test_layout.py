import numpy as np
import pytest

from src.layout import Warehouse, WarehouseConfig


@pytest.fixture
def wh():
    # 3 aisles, 10 slots per aisle (5 positions per side), 1 m spacing, pitch 5 m
    return Warehouse(WarehouseConfig(n_aisles=3, slots_per_aisle=10, slot_spacing=1.0,
                                     aisle_width=3.0, rack_depth=1.0, depot_offset=2.0,
                                     back_cross_aisle=True, cross_aisle_width=2.0))


def test_slot_coordinates(wh):
    # slot 0 and 1 face each other at the first position of aisle 0
    assert wh.slot_x[0] == wh.slot_x[1] == 0
    assert wh.slot_y[0] == wh.slot_y[1] == 0.5
    assert wh.slot_y[9] == 4.5
    assert wh.slot_x[10] == 5.0  # aisle 1 at one pitch


def test_same_aisle_is_straight_walk(wh):
    assert wh.slot_distance(0, 8) == pytest.approx(4.0)
    assert wh.slot_distance(0, 1) == pytest.approx(0.0)  # opposite faces


def test_different_aisles_use_cross_aisle(wh):
    # front_y = -1, back_y = 5 + 1 = 6
    # slot 0 (x=0,y=0.5) -> slot 10 (x=5,y=0.5): front: 1.5 + 5 + 1.5 = 8
    assert wh.slot_distance(0, 10) == pytest.approx(8.0)
    # slot 8 (y=4.5) -> slot 18 (y=4.5): back is shorter: 1.5 + 5 + 1.5 = 8 (front would be 16)
    assert wh.slot_distance(8, 18) == pytest.approx(8.0)


def test_not_euclidean(wh):
    d = wh.slot_distance(0, 18)
    eucl = np.hypot(wh.slot_x[0] - wh.slot_x[18], wh.slot_y[0] - wh.slot_y[18])
    assert d > eucl


def test_front_only_layout():
    wh = Warehouse(WarehouseConfig(n_aisles=3, slots_per_aisle=10, back_cross_aisle=False,
                                   cross_aisle_width=2.0))
    # without a back cross-aisle the picker must return to the front
    assert wh.slot_distance(8, 18) == pytest.approx(5.5 + 5 + 5.5)


def test_metric_properties(wh):
    rng = np.random.default_rng(0)
    slots = rng.choice(wh.cfg.n_slots, size=12, replace=False)
    D = wh.distance_matrix(slots)
    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0)
    n = len(D)
    for i in range(n):  # triangle inequality
        for j in range(n):
            assert np.all(D[i, j] <= D[i, :] + D[:, j] + 1e-9)


def test_depot_distance(wh):
    # depot at x = 5 (centre), y = -1 - 2 = -3; slot 10 is at (5, 0.5) -> 3.5
    assert wh.depot_dist[10] == pytest.approx(3.5)
    assert wh.distance_matrix([10])[0, 1] == pytest.approx(3.5)
    # aisle 0 slot 0: 2 (to front) + 5 (across) + 1.5 = 8.5
    assert wh.depot_dist[0] == pytest.approx(8.5)
