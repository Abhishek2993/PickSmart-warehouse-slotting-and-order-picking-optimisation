"""Reproduce every number and figure:  python -m src.run_all  [--quick]

Stages (each writes to results/):
 1. data + exploration          -> results/data_summary.json, figures/01_*.png
 2. layout diagram              -> figures/02_layout.png
 3. affinity tuning (train-only validation split) -> tables/affinity_tuning_validation.csv
 4. fit slotting strategies on training orders; heatmaps of TEST picks -> figures/03_heatmaps.png
 5. main grid: slotting x routing (S-shape, largest gap) x batching (single, seed, CW) on TEST orders
                                -> tables/main_results.csv, tables/main_results.md
 6. optimal-routing comparison on a sample -> tables/routing_sample.csv
 7. headline reductions + paired bootstrap CI -> results/summary.json, figures/04_*.png
 8. route plot for one sample batch -> figures/05_route.png
 9. sensitivity (warehouse shape, cart capacity, department order) -> tables/sensitivity*.csv, figures/06_*.png
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import routing as rt
from . import slotting as sl
from .batching import batch_orders
from .data import ROOT, build_dataset
from .explore import explore
from .layout import Warehouse, WarehouseConfig, plot_layout
from .plotting import STRATEGY_COLORS, TEXT_2, apply_style, plt
from .simulate import PickConfig, evaluate
from .tune_affinity import best_params, tune

RES = ROOT / "results"
FIG = RES / "figures"
TAB = RES / "tables"

RANDOM_SEEDS = (0, 1, 2, 3, 4)
ROUTINGS = ("s_shape", "largest_gap")
BATCHINGS = ("single", "seed", "cw")
LABEL = {"random": "Random (5-seed mean)", "department": "Department (store-like)",
         "coi": "COI / ABC", "affinity": "Affinity clusters",
         "freq_by_aisle": "Ablation: frequency by aisle, no affinity",
         "s_shape": "S-shape", "largest_gap": "Largest gap", "optimal": "Optimal (TSP)",
         "single": "Single order", "seed": "Seed batching", "cw": "Clarke-Wright batching"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_strategies(ds, wh, train, aff_params, C=None):
    n = len(ds.skus)
    f = sl.pick_frequency(train, n)
    C = sl.cooccurrence(train, n) if C is None else C
    strategies = {f"random_{s}": sl.random_slotting(n, wh, s) for s in RANDOM_SEEDS}
    strategies["department"] = sl.department_slotting(ds.skus, wh)
    strategies["coi"] = sl.coi_slotting(f, wh)
    strategies["affinity"] = sl.affinity_window_slotting(train, wh, n, C=C, **aff_params)
    # ablation: identical block layout without co-picking (window = 1)
    strategies["freq_by_aisle"] = sl.affinity_window_slotting(train, wh, n, C=C, band=aff_params["band"], window=1)
    for k, a in strategies.items():
        assert len(np.unique(a)) == n, k
    return strategies


def family(name):
    return "random" if name.startswith("random_") else name


def run_grid(wh, strategies, orders, routings, batchings, pc):
    rows = []
    for name, a in strategies.items():
        for r in routings:
            for b in batchings:
                m = evaluate(wh, a, orders, r, b, pc)
                rows.append({"slotting": family(name), "variant": name, "routing": r, "batching": b, **m})
    return pd.DataFrame(rows)


def summarise(grid):
    """Average the random seeds; keep seed spread as sd."""
    keys = ["slotting", "routing", "batching"]
    cols = ["distance_per_order_m", "pick_time_per_order_s", "travel_time_per_order_s",
            "orders_per_tour", "travel_share_of_time"]
    g = grid.groupby(keys)
    out = g[cols].mean()
    out["distance_sd_over_seeds"] = g["distance_per_order_m"].std().fillna(0)
    out = out.reset_index()
    base = out[out.slotting == "random"].set_index(["routing", "batching"]).distance_per_order_m
    dep = out[out.slotting == "department"].set_index(["routing", "batching"]).distance_per_order_m
    idx = pd.MultiIndex.from_frame(out[["routing", "batching"]])
    out["reduction_vs_random_pct"] = (1 - out.distance_per_order_m.to_numpy() / base.reindex(idx).to_numpy()) * 100
    out["reduction_vs_department_pct"] = (1 - out.distance_per_order_m.to_numpy() / dep.reindex(idx).to_numpy()) * 100
    order = {"random": 0, "department": 1, "coi": 2, "freq_by_aisle": 3, "affinity": 4}
    out["_o"] = out.slotting.map(order)
    out["_r"] = out.routing.map({r: i for i, r in enumerate(ROUTINGS + ("optimal",))})
    out["_b"] = out.batching.map({b: i for i, b in enumerate(BATCHINGS)})
    return out.sort_values(["_r", "_b", "_o"]).drop(columns=["_o", "_r", "_b"]).reset_index(drop=True)


def to_markdown(df):
    d = df.copy()
    d["Slotting"] = d.slotting.map(LABEL)
    d["Routing"] = d.routing.map(LABEL)
    d["Batching"] = d.batching.map(LABEL)
    d["Distance / order (m)"] = d.distance_per_order_m.map(lambda v: f"{v:.1f}")
    d["Pick time / order (s)"] = d.pick_time_per_order_s.map(lambda v: f"{v:.0f}")
    d["vs random"] = d.reduction_vs_random_pct.map(lambda v: "-" if abs(v) < 1e-9 else f"{-v:+.1f}%")
    d["vs department"] = d.reduction_vs_department_pct.map(lambda v: "-" if abs(v) < 1e-9 else f"{-v:+.1f}%")
    cols = ["Routing", "Batching", "Slotting", "Distance / order (m)", "Pick time / order (s)",
            "vs random", "vs department"]
    return d[cols].to_markdown(index=False)


# ------------------------------------------------------------------ bootstrap (single-order picking)
def paired_bootstrap(wh, a_new, a_base_list, orders, router, n_boot=2000, seed=0):
    """Per-order paired comparison under single-order picking (orders <= capacity only, which is
    what single-order picking routes as one tour). Base = mean over the random seeds per order.
    Returns point estimate and 95% percentile CI of the % reduction in total distance."""
    d_new = np.array([router(wh, a_new[o]) for o in orders])
    d_base = np.mean([[router(wh, a[o]) for o in orders] for a in a_base_list], axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(orders), size=(n_boot, len(orders)))
    red = (1 - d_new[idx].sum(1) / d_base[idx].sum(1)) * 100
    return float((1 - d_new.sum() / d_base.sum()) * 100), float(np.percentile(red, 2.5)), float(np.percentile(red, 97.5))


# ------------------------------------------------------------------ figures
def heatmaps(wh, strategies, test_freq, path):
    apply_style()
    names = ["random_0", "department", "coi", "affinity"]
    vals = [sl.slot_values(strategies[k], test_freq, wh.cfg.n_slots) for k in names]
    vmax = np.percentile(np.concatenate(vals), 99.5)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    for ax, k, v in zip(axes.ravel(), names, vals):
        pw = sl.expected_one_way_distance(strategies[k], test_freq, wh)
        title = f"{LABEL[family(k)].replace(' (5-seed mean)', ' (seed 0)')}: pick-weighted depot distance {pw:.1f} m"
        plot_layout(wh, None, values=v, ax=ax, vmax=vmax, title=title, show_cbar=False)
    import matplotlib as mpl
    from .plotting import SEQ_CMAP
    sm = mpl.cm.ScalarMappable(cmap=SEQ_CMAP, norm=mpl.colors.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("test-set picks per slot (capped at 99.5th pct)")
    cb.outline.set_visible(False)
    fig.suptitle("Where the test-set picks happen under each slotting strategy (fitted on training orders)",
                 fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def reduction_bars(summary, path):
    apply_style()
    d = summary[summary.slotting.isin(["department", "coi", "affinity"])]
    combos = [(r, b) for r in ROUTINGS for b in BATCHINGS]
    strategies = ["department", "coi", "affinity"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.26
    x = np.arange(len(combos))
    for i, s in enumerate(strategies):
        v = [d[(d.slotting == s) & (d.routing == r) & (d.batching == b)].reduction_vs_random_pct.iloc[0]
             for r, b in combos]
        bars = ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=STRATEGY_COLORS[s], label=LABEL[s])
        for bx, bv in zip(bars, v):
            ax.text(bx.get_x() + bx.get_width() / 2, bv + (0.6 if bv >= 0 else -0.6), f"{bv:.0f}",
                    ha="center", va="bottom" if bv >= 0 else "top", fontsize=7.5, color=TEXT_2)
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{LABEL[r]}\n{LABEL[b]}" for r, b in combos], fontsize=8)
    ax.set_ylabel("% less travel than random slotting")
    ax.set_title("Travel-distance reduction vs. random slotting (test orders; same routing and batching)")
    ax.set_ylim(min(0, ax.get_ylim()[0]), ax.get_ylim()[1] * 1.18)
    ax.legend(ncols=3, loc="upper left", fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def route_plot(wh, strategies, test, pc, path):
    """One sample batch routed under random and affinity slotting with S-shape and optimal routing.

    The batch is chosen independently of any slotting: first-fit over wave 0 in wave order (each
    order is added if it still fits in the cart). (Choosing e.g. a Clarke-Wright batch formed under one slotting
    would favour that slotting, since CW groups orders whose slots are close under that layout.)"""
    apply_style()
    from matplotlib.colors import ListedColormap

    from .batching import make_waves
    wave = make_waves(len(test), pc.wave_size, pc.wave_seed)[0]
    batch, lines = [], 0
    for i in wave:
        if lines + len(test[i]) > pc.capacity:
            continue
        batch.append(int(i))
        lines += len(test[i])
    skus = np.unique(np.concatenate([test[i] for i in batch]))
    panels = [("random_0", "s_shape"), ("random_0", "optimal"), ("affinity", "s_shape"), ("affinity", "optimal")]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    out = {"batch_orders": len(batch), "batch_lines": lines, "batch_skus": int(len(skus))}
    for ax, (k, r) in zip(axes, panels):
        slots = strategies[k][skus]
        hl = np.zeros(wh.cfg.n_slots)
        hl[slots] = 1
        plot_layout(wh, None, values=hl, ax=ax, cmap=ListedColormap(["#f2f2f2", "#191919"]), vmax=1,
                    show_cbar=False)
        if r == "s_shape":
            pts, L = rt.s_shape_path(wh, slots), rt.s_shape(wh, slots)
        else:
            L, info = rt.optimal(wh, slots, return_tour=True)
            pts = rt.tour_path(wh, info)
        p = np.array(pts)
        col = STRATEGY_COLORS["affinity"] if k == "affinity" else STRATEGY_COLORS["department"]
        ax.plot(p[:, 0], p[:, 1], color=col, lw=1.6, alpha=0.9, zorder=5)
        name = "Affinity" if k == "affinity" else "Random (seed 0)"
        ax.set_title(f"{name}, {LABEL[r]}: {L:.0f} m", fontsize=10)
        out[f"{k}_{r}_m"] = round(float(L), 1)
    fig.suptitle(f"One batch ({len(batch)} orders, {len(skus)} SKUs, first-fit from wave 0) under two "
                 "slottings and two routing methods; black = pick slots", fontweight="bold", y=1.02)
    fig.savefig(path)
    plt.close(fig)
    return out


def remake_figures():
    """Redraw figures 04-06 from saved tables (no re-simulation): python -m src.run_all --figures-only"""
    ds = build_dataset()
    wh = Warehouse(WarehouseConfig())
    train, test = ds.orders("train"), ds.orders("test")
    tun = pd.read_csv(TAB / "affinity_tuning_validation.csv")
    strategies = fit_strategies(ds, wh, train, best_params(tun))
    reduction_bars(pd.read_csv(TAB / "main_results.csv"), FIG / "04_reduction_vs_random.png")
    rp = route_plot(wh, strategies, test, PickConfig(), FIG / "05_route.png")
    sensitivity_plot(pd.read_csv(TAB / "sensitivity.csv"), FIG / "06_sensitivity.png")
    sp = RES / "summary.json"
    if sp.exists():
        summ = json.loads(sp.read_text())
        summ["route_plot"] = rp
        sp.write_text(json.dumps(summ, indent=2))
    return rp


# ------------------------------------------------------------------ main
def main(quick=False):
    t0 = time.time()
    for d in (FIG, TAB):
        d.mkdir(parents=True, exist_ok=True)
    pc = PickConfig()
    log("1/9 data + exploration")
    ds = build_dataset()
    data_summary = explore(ds)
    train, test = ds.orders("train"), ds.orders("test")
    n = len(ds.skus)
    wh = Warehouse(WarehouseConfig())

    log("2/9 layout diagram")
    plot_layout(wh, FIG / "02_layout.png", values=wh.depot_dist,
                title=f"Layout ({wh.cfg.n_aisles} aisles x {wh.cfg.slots_per_aisle} slots), colour = walking "
                      "distance from depot", cbar_label="one-way metres from depot")

    log("3/9 affinity tuning on train-only validation split")
    tun = tune(ds, wh, verbose=False, caps=() if quick else (10, 20, 40))
    tun.to_csv(TAB / "affinity_tuning_validation.csv", index=False)
    aff = best_params(tun)
    log(f"     best affinity params: {aff}")

    log("4/9 fit strategies on training orders + heatmaps")
    C = sl.cooccurrence(train, n)
    strategies = fit_strategies(ds, wh, train, aff, C)
    f_te = sl.pick_frequency(test, n)
    heatmaps(wh, strategies, f_te, FIG / "03_heatmaps.png")

    log("5/9 main grid on test orders")
    grid = run_grid(wh, strategies, test, ROUTINGS, BATCHINGS, pc)
    grid.to_csv(TAB / "main_results_by_seed.csv", index=False)
    summary = summarise(grid)
    summary.to_csv(TAB / "main_results.csv", index=False)
    (TAB / "main_results.md").write_text(to_markdown(summary) + "\n")

    log("6/9 optimal routing on a sample")
    rng = np.random.default_rng(0)
    n_sample = 100 if quick else 300
    sample = [test[i] for i in np.sort(rng.choice(len(test), n_sample, replace=False))
              if len(test[i]) <= pc.capacity]
    rows = []
    for k, a in strategies.items():
        if k.startswith("random_") and k != "random_0":
            continue
        opt = lambda w, sl_: rt.optimal(w, sl_, time_limit=0.5)  # noqa: E731
        routers = {"s_shape": rt.s_shape, "largest_gap": rt.largest_gap, "optimal": opt}
        for r in ("s_shape", "largest_gap", "optimal"):
            d = np.array([routers[r](wh, a[o]) for o in sample])
            rows.append({"slotting": family(k), "variant": k, "routing": r, "batching": "single",
                         "orders": len(sample), "distance_per_order_m": d.mean()})
        # batched: CW batches (largest-gap savings) for the first waves
        waves_orders = test[:300]
        tours = batch_orders([a[o] for o in waves_orders], "cw", pc.capacity, rt.largest_gap, wh,
                             pc.wave_size, pc.wave_seed)
        for r in ("s_shape", "largest_gap", "optimal"):
            d = np.array([routers[r](wh, t.slots) for t in tours])
            rows.append({"slotting": family(k), "variant": k, "routing": r, "batching": "cw",
                         "orders": len(waves_orders), "tours": len(tours),
                         "distance_per_order_m": d.sum() / len(waves_orders)})
    rs = pd.DataFrame(rows)
    rs.to_csv(TAB / "routing_sample.csv", index=False)

    log("7/9 headline numbers + bootstrap CIs")
    single = [o for o in test if len(o) <= pc.capacity]
    rand = [strategies[f"random_{s}"] for s in RANDOM_SEEDS]
    head = {}
    for s in ("department", "coi", "freq_by_aisle", "affinity"):
        for r in ROUTINGS:
            est, lo, hi = paired_bootstrap(wh, strategies[s], rand, single, rt.ROUTERS[r])
            head[f"{s}_vs_random_{r}_single"] = {"pct": est, "ci95": [lo, hi]}
            est, lo, hi = paired_bootstrap(wh, strategies[s], [strategies["department"]], single, rt.ROUTERS[r])
            head[f"{s}_vs_department_{r}_single"] = {"pct": est, "ci95": [lo, hi]}
    reduction_bars(summary, FIG / "04_reduction_vs_random.png")

    log("8/9 route plot")
    rp = route_plot(wh, strategies, test, pc, FIG / "05_route.png")

    log("9/9 sensitivity")
    sens = sensitivity(ds, train, test, aff, pc, quick)
    sens.to_csv(TAB / "sensitivity.csv", index=False)
    dept_orders = department_order_sensitivity(ds, wh, test, pc)
    dept_orders.to_csv(TAB / "sensitivity_department_order.csv", index=False)
    sensitivity_plot(sens, FIG / "06_sensitivity.png")

    out = {"data": data_summary, "warehouse": wh.describe(), "pick_config": pc.__dict__,
           "affinity_params": aff, "single_order_bootstrap": head, "route_plot": rp,
           "runtime_s": round(time.time() - t0)}
    (RES / "summary.json").write_text(json.dumps(out, indent=2))
    log(f"done in {time.time() - t0:.0f} s")


def sensitivity(ds, train, test, aff, pc, quick=False):
    """Re-fit and re-evaluate on other warehouse shapes and cart capacities (largest gap routing)."""
    n = len(ds.skus)
    C = sl.cooccurrence(train, n)
    cases = [("base 20x100, cap 20", WarehouseConfig(), pc),
             ("long 10x200, cap 20", WarehouseConfig(n_aisles=10, slots_per_aisle=200), pc),
             ("wide 40x50, cap 20", WarehouseConfig(n_aisles=40, slots_per_aisle=50), pc),
             ("base 20x100, cap 10", WarehouseConfig(), PickConfig(capacity=10)),
             ("base 20x100, cap 40", WarehouseConfig(), PickConfig(capacity=40))]
    if quick:
        cases = cases[:2]
    rows = []
    f = sl.pick_frequency(train, n)
    for name, cfg, p in cases:
        wh = Warehouse(cfg)
        strategies = {f"random_{s}": sl.random_slotting(n, wh, s) for s in RANDOM_SEEDS}
        strategies["department"] = sl.department_slotting(ds.skus, wh)
        strategies["coi"] = sl.coi_slotting(f, wh)
        strategies["affinity"] = sl.affinity_window_slotting(train, wh, n, C=C, **aff)
        batchings = ("single", "cw") if p.capacity == pc.capacity else ("cw",)
        g = run_grid(wh, strategies, test, ("largest_gap",), batchings, p)
        s = summarise(g)
        s.insert(0, "case", name)
        rows.append(s)
        log(f"     {name} done")
    return pd.concat(rows, ignore_index=True)


def department_order_sensitivity(ds, wh, test, pc, n_orders=20):
    """The store-like layout depends on an arbitrary department sequence: how much?"""
    rows = []
    deps = np.sort(ds.skus.department_id.unique())
    rng = np.random.default_rng(123)
    for k in range(n_orders):
        order = deps if k == 0 else rng.permutation(deps)
        a = sl.department_slotting(ds.skus, wh, dept_order=order)
        m = evaluate(wh, a, test, "largest_gap", "single", pc)
        rows.append({"perm": k, "by_id": k == 0, "distance_per_order_m": m["distance_per_order_m"]})
    return pd.DataFrame(rows)


def sensitivity_plot(sens, path):
    apply_style()
    d = sens[(sens.slotting != "random") & (sens.batching == "cw")]
    cases = list(dict.fromkeys(d.case))
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.26
    x = np.arange(len(cases))
    for i, s in enumerate(["department", "coi", "affinity"]):
        v = [d[(d.case == c) & (d.slotting == s)].reduction_vs_random_pct.iloc[0] for c in cases]
        bars = ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=STRATEGY_COLORS[s], label=LABEL[s])
        for bx, bv in zip(bars, v):
            ax.text(bx.get_x() + bx.get_width() / 2, bv + (0.5 if bv >= 0 else -0.5), f"{bv:.0f}",
                    ha="center", va="bottom" if bv >= 0 else "top", fontsize=7.5, color=TEXT_2)
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cases, fontsize=8)
    ax.set_ylabel("% less travel than random slotting")
    ax.set_title("Sensitivity: warehouse shape and cart capacity (largest gap + Clarke-Wright batching)")
    ax.set_ylim(min(0, ax.get_ylim()[0]), ax.get_ylim()[1] * 1.18)
    ax.legend(ncols=3, loc="upper left", fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller tuning grid, TSP sample and sensitivity set")
    ap.add_argument("--figures-only", action="store_true", help="redraw figures 04-06 from saved tables")
    args = ap.parse_args()
    if args.figures_only:
        print(remake_figures())
    else:
        main(quick=args.quick)
