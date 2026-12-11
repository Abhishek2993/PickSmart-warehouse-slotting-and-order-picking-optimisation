"""Tune the affinity-slotting hyper-parameters on a validation split of the TRAINING orders.

Fit (co-occurrence, frequencies) on the earlier 80% of each customer's training orders, score
on their later 20% with single-order picking under S-shape and largest-gap routing, and pick
the affinity (band, window) with the lowest mean of the two. The test set is never used here.

Also recorded: the first design (capped agglomerative clustering, ``affinity_agglomerative``),
which lost to its own control and was replaced.

A control (``control_no_clustering``: identical block placement, every SKU its own cluster) shows
how much of any affinity gain is due to co-picking rather than to the block layout itself.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import slotting as sl
from .data import ROOT, build_dataset, validation_split
from .layout import Warehouse
from .simulate import evaluate

CAPS = (10, 20, 40)           # agglomerative (first design, kept for the record)
BANDS = (10, 25, 50)
WINDOWS = (1.5, 2, 3, 5)       # window = 1 is the control


def tune(ds=None, wh=None, caps=CAPS, bands=BANDS, windows=WINDOWS, verbose=True) -> pd.DataFrame:
    ds = ds or build_dataset()
    wh = wh or Warehouse()
    n = len(ds.skus)
    fit, val = validation_split(ds)
    f = sl.pick_frequency(fit, n)
    C = sl.cooccurrence(fit, n)

    def score(name, a, **kw):
        r = {k: evaluate(wh, a, val, k, "single")["distance_per_order_m"] for k in ("s_shape", "largest_gap")}
        row = {"strategy": name, **kw, **r, "mean": (r["s_shape"] + r["largest_gap"]) / 2}
        if verbose:
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        return row

    rows = [score("random_seed0", sl.random_slotting(n, wh, 0)), score("coi", sl.coi_slotting(f, wh))]
    # control: same block placement but no clustering (each SKU its own cluster). If affinity only
    # matches this, its gain comes from concentrating picks in fewer aisles, not from co-picking.
    singletons = [np.array([i]) for i in range(n)]
    for band in bands:
        a = sl.affinity_slotting(fit, wh, n, cluster_cap=1, band=band, C=C, clusters=singletons)
        rows.append(score("control_no_clustering", a, band=band, window=1.0))
    for band in bands:
        for w in windows:
            a = sl.affinity_window_slotting(fit, wh, n, band=band, window=w, C=C)
            rows.append(score("affinity", a, band=band, window=float(w)))
    for cap in caps:
        t = time.time()
        clusters = sl.capped_agglomerative(C, cap)
        for band in bands:
            a = sl.affinity_slotting(fit, wh, n, cluster_cap=cap, band=band, C=C, clusters=clusters)
            rows.append(score("affinity_agglomerative", a, cluster_cap=cap, band=band))
        if verbose:
            print(f"  cap {cap}: {time.time() - t:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df["fit_orders"], df["val_orders"] = len(fit), len(val)
    return df


def best_params(df: pd.DataFrame) -> dict:
    aff = df[df.strategy == "affinity"].sort_values(["mean", "band", "window"])
    r = aff.iloc[0]
    return {"band": int(r.band), "window": float(r.window)}


if __name__ == "__main__":
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df = tune()
    df.to_csv(out / "affinity_tuning_validation.csv", index=False)
    print("best:", best_params(df))
