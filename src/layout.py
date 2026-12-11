"""Warehouse layout and aisle-walking distance model.

Layout (top view, depot at the front):

        back cross-aisle (y = L + c)   <- only used by routing heuristics
    |  ||  ||  ||  |
    |A0||A1||A2||A3|    each pick aisle has slots on BOTH sides (left/right rack)
    |  ||  ||  ||  |
    ================    front cross-aisle (y = 0)
           D            depot, centred at the front (y = -depot_offset)

Coordinates
-----------
* x: centre-line of pick aisle ``a`` is at ``x_a = a * aisle_pitch`` where
  ``aisle_pitch = aisle_width + 2 * rack_depth`` (one rack each side of the aisle).
* y: slot position ``k`` along an aisle (0 = nearest the front) sits at
  ``y_k = (k // 2 + 0.5) * slot_spacing``; slots ``2j`` and ``2j+1`` face each
  other across the aisle (left/right), so a picker standing in the aisle
  reaches both without extra walking.

Distance rules (Manhattan-style, no diagonal shortcuts through racks)
---------------------------------------------------------------------
* Same aisle: |y1 - y2|.
* Different aisles: the picker must leave through a cross-aisle. With a front
  cross-aisle only, that is ``y1 + |x1 - x2| + y2``. If a back cross-aisle exists
  (``back_cross_aisle=True``) the shorter of front and back is used.
* Depot: (x_depot, -depot_offset); depot -> slot = depot_offset + |x_d - x_a| + y.

All distances are in metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class WarehouseConfig:
    n_aisles: int = 20
    slots_per_aisle: int = 100          # both sides combined (50 per side)
    slot_spacing: float = 1.0           # metres between consecutive slot positions along an aisle
    aisle_width: float = 3.0            # walkable aisle width
    rack_depth: float = 1.0             # depth of one rack face
    depot_offset: float = 2.0           # distance from depot to the front cross-aisle
    back_cross_aisle: bool = True       # needed for S-shape / largest-gap routing
    cross_aisle_width: float = 2.0      # adds walking when switching between front/back cross aisles

    @property
    def n_slots(self) -> int:
        return self.n_aisles * self.slots_per_aisle

    @property
    def aisle_pitch(self) -> float:
        return self.aisle_width + 2 * self.rack_depth

    @property
    def aisle_length(self) -> float:
        """Length of the pick face along y (front cross-aisle edge to back)."""
        return (self.slots_per_aisle // 2) * self.slot_spacing

    @property
    def back_y(self) -> float:
        """y of the back cross-aisle centre-line."""
        return self.aisle_length + self.cross_aisle_width / 2

    @property
    def front_y(self) -> float:
        return -self.cross_aisle_width / 2

    @property
    def depot_xy(self) -> tuple[float, float]:
        x = (self.n_aisles - 1) * self.aisle_pitch / 2
        return x, self.front_y - self.depot_offset


@dataclass
class Warehouse:
    cfg: WarehouseConfig = field(default_factory=WarehouseConfig)

    def __post_init__(self):
        c = self.cfg
        s = np.arange(c.n_slots)
        self.slot_aisle = s // c.slots_per_aisle
        k = s % c.slots_per_aisle
        self.slot_side = k % 2                                  # 0 = left rack, 1 = right rack
        self.slot_x = self.slot_aisle * c.aisle_pitch           # picker stands on aisle centre-line
        self.slot_y = (k // 2 + 0.5) * c.slot_spacing
        self.depot_x, self.depot_y = c.depot_xy
        self.front_y = c.front_y
        self.back_y = c.back_y
        self.depot_dist = self._depot_to_slot()

    # ------------------------------------------------------------------ distances
    def _depot_to_slot(self) -> np.ndarray:
        """Shortest aisle-walking distance from depot to every slot (one-way)."""
        c = self.cfg
        dx = np.abs(self.slot_x - self.depot_x)
        via_front = (self.front_y - self.depot_y) + dx + (self.slot_y - self.front_y)
        return via_front

    def point_distance(self, x1, y1, x2, y2):
        """Aisle-walking distance between two points that lie on aisle centre-lines
        (or on the front/back cross-aisle, or the depot). Vectorised."""
        x1, y1, x2, y2 = map(np.asarray, (x1, y1, x2, y2))
        same_x = np.isclose(x1, x2)
        dx = np.abs(x1 - x2)
        c = self.cfg
        # Points in front of the front cross-aisle (depot) are reached via the front aisle.
        fy = self.front_y
        via_front = np.abs(y1 - fy) + dx + np.abs(y2 - fy)
        if c.back_cross_aisle:
            by = self.back_y
            # back route only meaningful for points inside the pick area
            via_back = np.abs(by - y1) + dx + np.abs(by - y2)
            in_area = (y1 >= fy) & (y2 >= fy)
            cross = np.where(in_area, np.minimum(via_front, via_back), via_front)
        else:
            cross = via_front
        return np.where(same_x, np.abs(y1 - y2), cross)

    def slot_distance(self, s1, s2):
        """Aisle-walking distance between slots (vectorised over arrays)."""
        s1 = np.asarray(s1)
        s2 = np.asarray(s2)
        return self.point_distance(self.slot_x[s1], self.slot_y[s1], self.slot_x[s2], self.slot_y[s2])

    def distance_matrix(self, slots) -> np.ndarray:
        """Full (n+1)x(n+1) distance matrix; index 0 is the depot, 1..n are ``slots``."""
        slots = np.asarray(slots)
        xs = np.concatenate([[self.depot_x], self.slot_x[slots]])
        ys = np.concatenate([[self.depot_y], self.slot_y[slots]])
        return self.point_distance(xs[:, None], ys[:, None], xs[None, :], ys[None, :])

    # ------------------------------------------------------------------ helpers
    def slots_by_depot_distance(self) -> np.ndarray:
        """Slot ids ordered from closest to farthest from the depot (stable tie-break)."""
        return np.lexsort((self.slot_side, self.slot_y, self.depot_dist))

    def describe(self) -> str:
        c = self.cfg
        return (f"{c.n_aisles} aisles x {c.slots_per_aisle} slots = {c.n_slots} slots; "
                f"aisle length {c.aisle_length:.0f} m, pitch {c.aisle_pitch:.1f} m, "
                f"warehouse width {(c.n_aisles - 1) * c.aisle_pitch:.0f} m")


def plot_layout(wh: "Warehouse", path, values=None, title=None, ax=None, cmap=None, vmax=None,
                show_cbar=True, cbar_label="picks per slot"):
    """Top-view drawing of the warehouse. ``values`` (one per slot) colours the slots."""
    from matplotlib.patches import Rectangle
    from .plotting import NEUTRAL, SEQ_CMAP, TEXT_2, apply_style, plt

    apply_style()
    c = wh.cfg
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(max(5, c.n_aisles * 0.75), 5.6))
    ax.set_aspect("equal")
    ax.grid(False)
    cmap = cmap or SEQ_CMAP
    if values is not None:
        vmax = vmax or float(np.nanmax(values))
    sw = c.rack_depth
    for s in range(c.n_slots):
        side = -1 if wh.slot_side[s] == 0 else 1
        x0 = wh.slot_x[s] + side * c.aisle_width / 2 - (sw if side < 0 else 0)
        y0 = wh.slot_y[s] - c.slot_spacing / 2
        fc = "#f2f2f2" if values is None else cmap(min(values[s] / vmax, 1.0))
        ax.add_patch(Rectangle((x0, y0), sw, c.slot_spacing, facecolor=fc, edgecolor="none"))
    # rack outlines
    for a in range(c.n_aisles):
        for side in (-1, 1):
            x0 = a * c.aisle_pitch + side * c.aisle_width / 2 - (sw if side < 0 else 0)
            ax.add_patch(Rectangle((x0, 0), sw, c.aisle_length, fill=False, edgecolor=NEUTRAL, lw=0.6))
    xmin = -c.aisle_pitch / 2
    xmax = (c.n_aisles - 1) * c.aisle_pitch + c.aisle_pitch / 2
    ax.axhline(wh.front_y, color=NEUTRAL, lw=0.6, ls=":")
    ax.text(xmax + 0.5, wh.front_y, "front cross-aisle", fontsize=7, color=TEXT_2, va="center", ha="right",
            bbox=dict(fc="white", ec="none", pad=0.5))
    if c.back_cross_aisle:
        ax.axhline(wh.back_y, color=NEUTRAL, lw=0.6, ls=":")
        ax.text(xmax + 0.5, wh.back_y, "back cross-aisle", fontsize=7, color=TEXT_2, va="center", ha="right",
                bbox=dict(fc="white", ec="none", pad=0.5))
    ax.plot(wh.depot_x, wh.depot_y, marker="s", ms=9, color="#191919")
    ax.annotate("depot", (wh.depot_x, wh.depot_y), xytext=(8, -3), textcoords="offset points",
                fontsize=8, color=TEXT_2)
    ax.set_xlim(xmin - 1, xmax + 1)
    ax.set_ylim(wh.depot_y - 3, wh.back_y + 3)
    ax.set_xticks([a * c.aisle_pitch for a in range(c.n_aisles)])
    ax.set_xticklabels([str(a + 1) for a in range(c.n_aisles)], fontsize=7)
    ax.set_xlabel("aisle")
    ax.set_ylabel("metres from front")
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title)
    if values is not None and show_cbar:
        import matplotlib as mpl
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0, vmax))
        cb = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label(cbar_label)
        cb.outline.set_visible(False)
    if own:
        fig.savefig(path)
        plt.close(fig)
    return ax
