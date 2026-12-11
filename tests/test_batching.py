import numpy as np
import pytest

from src import routing as rt
from src.batching import batch_orders, make_waves
from src.layout import Warehouse, WarehouseConfig


@pytest.fixture
def setup():
    wh = Warehouse(WarehouseConfig(n_aisles=6, slots_per_aisle=40))
    rng = np.random.default_rng(0)
    orders = [rng.choice(wh.cfg.n_slots, size=rng.integers(1, 9), replace=False) for _ in range(60)]
    orders.append(rng.choice(wh.cfg.n_slots, size=25, replace=False))   # oversized order
    return wh, orders


@pytest.mark.parametrize("policy", ["single", "seed", "cw"])
def test_capacity_and_coverage(setup, policy):
    wh, orders = setup
    cap = 10
    tours = batch_orders(orders, policy, cap, rt.largest_gap, wh, wave_size=20, seed=0)
    assert all(t.lines <= cap for t in tours)
    assert sum(t.lines for t in tours) == sum(len(o) for o in orders)          # every line picked once
    assert sum(t.n_orders for t in tours) == pytest.approx(len(orders))         # every order served once
    picked = np.sort(np.concatenate([t.slots for t in tours]))
    assert np.array_equal(picked, np.sort(np.concatenate(orders)))


def test_batching_reduces_distance(setup):
    wh, orders = setup
    d = {p: sum(rt.largest_gap(wh, t.slots) for t in batch_orders(orders, p, 20, rt.largest_gap, wh, 30, 0))
         for p in ("single", "seed", "cw")}
    assert d["seed"] < d["single"] and d["cw"] < d["single"]


def test_waves_partition_orders():
    w = make_waves(105, 20, seed=1)
    assert sorted(np.concatenate(w).tolist()) == list(range(105))
    assert [len(x) for x in w] == [20] * 5 + [5]
