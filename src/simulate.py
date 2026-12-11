"""Evaluate a slotting x routing x batching policy on a set of orders."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .batching import batch_orders
from .layout import Warehouse
from .routing import ROUTERS


@dataclass(frozen=True)
class PickConfig:
    walking_speed: float = 1.0      # m/s, picker pushing a cart
    pick_time: float = 10.0         # s per order line (search, grab, scan, place)
    capacity: int = 20              # order lines per cart / tour
    wave_size: int = 100            # orders released together (batching window)
    wave_seed: int = 0


def evaluate(wh: Warehouse, assign: np.ndarray, orders: list[np.ndarray], routing: str,
             batching: str, pc: PickConfig = PickConfig(), router_kwargs: dict | None = None) -> dict:
    """orders: list of SKU-index arrays. Returns totals and per-order averages."""
    router = ROUTERS[routing]
    if router_kwargs:
        base = router
        router = lambda w, s: base(w, s, **router_kwargs)  # noqa: E731
    order_slots = [assign[o] for o in orders]
    # batches are always formed with a heuristic router (for 'optimal' we use largest gap to form
    # the batches, then route each tour optimally) so batching cost stays tractable
    batch_router = ROUTERS["largest_gap"] if routing == "optimal" else router
    tours = batch_orders(order_slots, batching, pc.capacity, batch_router, wh, pc.wave_size, pc.wave_seed)
    dist = np.array([router(wh, t.slots) for t in tours])
    lines = sum(t.lines for t in tours)
    n = len(orders)
    travel_s = dist.sum() / pc.walking_speed
    return {
        "orders": n,
        "tours": len(tours),
        "lines": int(lines),
        "total_distance_m": float(dist.sum()),
        "distance_per_order_m": float(dist.sum() / n),
        "distance_per_line_m": float(dist.sum() / lines),
        "travel_time_per_order_s": float(travel_s / n),
        "pick_time_per_order_s": float((travel_s + lines * pc.pick_time) / n),
        "travel_share_of_time": float(travel_s / (travel_s + lines * pc.pick_time)),
        "orders_per_tour": float(n / len(tours)),
        **{f"cfg_{k}": v for k, v in asdict(pc).items()},
    }
