"""Stage 1 - data exploration: figures + summary numbers in results/."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import ROOT, build_dataset
from .plotting import SERIES, TEXT_2, apply_style, plt

FIG = ROOT / "results" / "figures"


def explore(ds=None, out: Path = FIG) -> dict:
    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    ds = ds or build_dataset()
    L, S = ds.lines, ds.skus
    tr, te = L[L.split == "train"], L[L.split == "test"]
    f_tr = tr.sku.value_counts().reindex(S.sku, fill_value=0).to_numpy()
    f_te = te.sku.value_counts().reindex(S.sku, fill_value=0).to_numpy()

    # Pareto (training picks)
    fs = np.sort(f_tr)[::-1]
    cum = np.cumsum(fs) / fs.sum()
    n = len(fs)
    share = {p: float(cum[int(np.ceil(p * n)) - 1]) for p in (0.05, 0.10, 0.20, 0.50)}

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(np.arange(1, n + 1) / n * 100, cum * 100, color=SERIES[0])
    for p in (0.2,):
        ax.axvline(p * 100, color=TEXT_2, lw=0.8, ls="--")
        ax.annotate(f"top {p:.0%} of SKUs = {share[p]:.0%} of picks", (p * 100, share[p] * 100),
                    xytext=(28, share[p] * 100 - 18), fontsize=9, color=TEXT_2,
                    arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8))
    ax.set(xlabel="SKUs ranked by training pick frequency (% of 2,000)", ylabel="cumulative % of picks",
           title="Pick demand is concentrated (training orders)", xlim=(0, 100), ylim=(0, 101))
    fig.savefig(out / "01_pareto.png"); plt.close(fig)

    # basket size
    size = L.groupby("order_id").agg(n=("sku", "size"), split=("split", "first"))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.arange(1, 42) - 0.5
    ax.hist(size.n.clip(upper=40), bins=bins, color=SERIES[0], edgecolor="white", linewidth=1)
    ax.set(xlabel="order lines per order (in the 2,000-SKU assortment; 40 = 40+)", ylabel="orders",
           title=f"Basket size: mean {size.n.mean():.1f}, median {size.n.median():.0f} lines")
    fig.savefig(out / "01_basket_size.png"); plt.close(fig)

    # department share of picks
    dep = tr.merge(S[["sku", "department"]], on="sku").department.value_counts(normalize=True)
    nsku = S.department.value_counts()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    d = dep.sort_values()
    ax.barh(d.index, d.values * 100, color=SERIES[0], height=0.7)
    for y, (k, v) in enumerate(d.items()):
        lab = f"{v:.0%}" if v >= 0.01 else f"{v:.1%}"
        ax.text(v * 100 + 0.4, y, f"{lab} ({nsku.get(k, 0)} SKUs)", va="center", fontsize=8, color=TEXT_2)
    ax.set(xlabel="% of training picks", title="Picks by Instacart department", xlim=(0, d.max() * 100 + 9))
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "01_departments.png"); plt.close(fig)

    # train vs test frequency stability (per order rates)
    r_tr = f_tr / ds.info["train_orders"]
    r_te = f_te / ds.info["test_orders"]
    rho = spearmanr(f_tr, f_te).statistic
    top_tr = set(np.argsort(-f_tr)[:200])
    top_te = set(np.argsort(-f_te)[:200])
    overlap = len(top_tr & top_te) / 200
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    pos = f_te > 0
    ax.text(0.03, 0.97, f"{(~pos).sum()} SKUs with no test picks not shown", transform=ax.transAxes,
            va="top", fontsize=8, color=TEXT_2)
    ax.scatter(r_tr[pos] * 100, r_te[pos] * 100, s=8, color=SERIES[0], alpha=0.35, linewidths=0)
    lim = [5e-3, max(r_tr.max(), r_te.max()) * 130]
    ax.plot(lim, lim, color=TEXT_2, lw=0.8, ls="--")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
           xlabel="% of training orders containing SKU", ylabel="% of test orders containing SKU",
           title=f"Fast movers stay fast (Spearman ρ = {rho:.2f})")
    fig.savefig(out / "01_train_test_stability.png"); plt.close(fig)

    summary = {**ds.info,
               "top5pct_sku_pick_share": share[0.05], "top10pct_sku_pick_share": share[0.10],
               "top20pct_sku_pick_share": share[0.20], "top50pct_sku_pick_share": share[0.50],
               "train_test_spearman": float(rho), "top200_overlap_train_test": overlap,
               "skus_never_picked_in_train": int((f_tr == 0).sum()),
               "skus_never_picked_in_test": int((f_te == 0).sum()),
               "departments": int(S.department.nunique()), "aisles": int(S.aisle.nunique()),
               "max_lines_per_order": int(size.n.max()),
               "orders_over_20_lines": float((size.n > 20).mean())}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    for k, v in explore().items():
        print(f"{k:38s} {v:.3f}" if isinstance(v, float) else f"{k:38s} {v}")
