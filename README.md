# PickSmart: warehouse slotting and order-picking optimisation

**How much walking can a picker-to-parts warehouse save through better slotting (which SKU goes in which slot), routing and order batching, measured on orders the methods have never seen?**

PickSmart builds a parallel-aisle warehouse model, fills it with the 2,000 fastest-moving SKUs from the public [Instacart Market Basket](https://www.kaggle.com/competitions/instacart-market-basket-analysis) dataset, fits four slotting strategies on past orders, and simulates picking the *later* orders under three routing methods and three batching policies.

TBD_HEADLINE

---

## Contents
1. [Business problem](#1-business-problem)
2. [Data](#2-data)
3. [Warehouse model](#3-warehouse-model)
4. [Methods](#4-methods)
5. [Results](#5-results)
6. [Sensitivity](#6-sensitivity)
7. [Limitations](#7-limitations)
8. [Reproduce](#8-reproduce)
9. [Repository layout](#9-repository-layout)
10. [Resume summary](#10-resume-summary)

---

## 1. Business problem

Order picking is usually the most labour-intensive warehouse activity. The figure most often quoted is that it accounts for about **55% of warehouse operating cost** (Tompkins et al., *Facilities Planning*; de Koster, Le-Duc & Roodbergen 2007, *EJOR*). In manual picker-to-parts systems, roughly half of a picker's time is spent **travelling** between pick locations. Travel time doesn't add value, and it's the part of the job that layout and planning decisions control most directly:

* **Slotting**: put the SKUs that are picked most, and picked together, where they're cheap to reach.
* **Routing**: the sequence in which the picker visits the pick locations.
* **Batching**: pick several customer orders in one tour so the walk is shared.

## 2. Data

Instacart Market Basket Analysis (Kaggle): 3.4M grocery orders from 206k customers. Files used: `orders.csv`, `order_products__prior.csv`, `products.csv`, `aisles.csv`, `departments.csv`.

| Step | What and why |
|---|---|
| Customer sample | Customers shuffled with seed 42 and taken until **~50,000 orders**. Whole customers are kept so their order sequence is intact. |
| Time-ordered hold-out | Instacart `order_id` is **not chronological**: it rises with a customer's `order_number` for only 2.4% of customers, and the data has no dates. So the test set is **each customer's last 20% of orders** by `order_number`. |
| Assortment | The warehouse stocks the **2,000 SKUs** in the most prior orders, counted over all prior orders *minus the sampled test orders*. Order lines for other SKUs are dropped. |
| Leakage control | Slotting is fitted on training orders only. Affinity parameters are tuned on a validation split *inside* the training orders. Test orders are used once, for the final evaluation. |

TBD_DATA_TABLE

<p float="left">
  <img src="results/figures/01_pareto.png" width="48%"/>
  <img src="results/figures/01_train_test_stability.png" width="40%"/>
</p>

TBD_DATA_TEXT

## 3. Warehouse model

```
        back cross-aisle ─────────────────────────────────────────────
        ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃   ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃
        ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ … ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃    20 pick aisles, each 50 m long,
        ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃   ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃    racks on both sides,
        ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃   ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃ ┃    50 slot positions per side (1 m)
        front cross-aisle ────────────────────────────────────────────
                                   ■ depot (dispatch point)
```

![Layout](results/figures/02_layout.png)

* `WarehouseConfig` sets aisles, slots per aisle, slot spacing, aisle width, rack depth, depot offset and whether there is a back cross-aisle. The default is 20 aisles × 100 slots = **2,000 slots, one per SKU**: a 95 m × 50 m pick area with a 5 m aisle pitch.
* **Distance follows the aisles (Manhattan-style).** Within an aisle it's |Δy|. Between aisles the picker must go round through the front or back cross-aisle, whichever is shorter. The two faces of an aisle are reachable from the same spot. On average, aisle-walking distance between two slots is **67.7 m, against 40.2 m in a straight line**. Using Euclidean distance would badly understate travel.
* `tests/test_layout.py` checks hand-calculated distances, symmetry, the triangle inequality, the depot distance and the front-only (no back aisle) variant.

## 4. Methods

### Slotting (fitted on training orders)

| Strategy | Rule |
|---|---|
| **(a) Random** | Uniform random slot per SKU. Baseline, **averaged over 5 seeds**. |
| **(b) Department** (current-state proxy) | Store-like: SKUs grouped by Instacart department → aisle → product id, filled aisle by aisle from the left wall, front to back. The department order is arbitrary (by id), so §6 also tests 20 random department orders. |
| **(c) COI / ABC** | Cube-per-order index = slot space ÷ pick frequency. With one equal slot per SKU this reduces to ranking by pick frequency: the most-picked SKU goes in the slot with the shortest walk from the depot. |
| **(d) Affinity** | (1) Co-occurrence matrix *C* of training orders (*C*ᵢⱼ = number of orders containing both *i* and *j*). (2) Aisle blocks are filled best-first, nearest the depot first. (3) Each block chooses from a **frequency window**: the next `window × block size` unassigned SKUs by pick frequency. It is seeded with the fastest of them, then grown greedily with the SKU whose orders most often contain a SKU already in the block: score(*j*) = Σᵢ∈block *C*ᵢⱼ / *f*ⱼ. (4) Within a block, the fastest SKUs go nearest the front. The window keeps fast movers in front and the greedy step groups co-picked SKUs. Tuned on validation: **whole-aisle blocks, window = 2×**. |

**How the affinity design was chosen (also reported in `results/tables/affinity_tuning_validation.csv`).** The first design was capped average-linkage clustering, with clusters placed by pick density. It *lost* to plain COI on validation (301.2 vs 299.1 m/order). It also lost to a **no-clustering control**: the same block layout with each SKU its own cluster, which scored 281.5. That showed most of the potential gain comes from *concentrating fast movers in a few aisles*, and that unconstrained clustering was dragging slow movers into prime aisles. The windowed design above beats its own control (window = 1) on validation, at 274.2 vs 281.5 m/order. The control also appears in the test results as an **ablation row**, so the share of the gain due to co-picking is visible.

### Routing

| Method | Rule |
|---|---|
| **S-shape (traversal)** | Every aisle containing a pick is walked end to end. With an odd number of aisles, one end aisle is entered and left from the front. Both sweep directions are tried. |
| **Largest gap** (Hall 1993) | The leftmost and rightmost pick aisles are traversed. Each middle aisle is entered from the front and/or back so that the largest gap between adjacent stops is never walked. |
| **Optimal (TSP)** | Shortest tour using exact aisle-walking distances: **exact Held–Karp DP** for ≤ 12 stops, otherwise **OR-Tools** with guided local search (0.5 s limit; near-optimal, not proven optimal). Run on a sample because it's slower. |

`tests/test_routing.py` checks hand-calculated S-shape and largest-gap routes, that each plotted path's length equals the computed distance, that optimal ≤ both heuristics on 200 random pick lists, Held–Karp against brute force, and OR-Tools within 2% of exact.

### Batching and pick time

* **Cart capacity N = 20 order lines** (configurable). An order bigger than the cart is split into ≤ N-line chunks under every policy.
* Orders are released in **waves of 100** (random, seeded). Instacart has no timestamps, so these waves are simulated. Batches never span waves.
* **Single-order picking**: one order per tour.
* **Seed batching**: the seed is the order touching the most aisles. Orders adding the fewest *new* aisles are added until the cart is full.
* **Clarke-Wright savings** (CW(i) variant): savings for pair *i, j* = d(*i*) + d(*j*) − d(*i* ∪ *j*), using the routing method in use. Pairs are merged in descending order of savings while capacity allows.
* **Pick time = travel distance ÷ 1.0 m/s + 10 s per order line** (both configurable in `PickConfig`). Results are reported **per order**: total over all tours ÷ number of orders.

## 5. Results

All numbers below are on the **10,144 held-out test orders**, written by `python -m src.run_all` to `results/tables/main_results.md`. Reductions compare like with like (same routing and batching).

TBD_RESULTS

## 6. Sensitivity

TBD_SENSITIVITY

## 7. Limitations

* **Single picker.** No congestion, aisle blocking or picker interference. Concentrating fast movers in three central aisles, which is exactly what the best layouts do, would cause congestion with many pickers, so real gains would be lower.
* **No replenishment**, slot capacity or restocking travel. Each SKU has exactly one slot of equal size, so COI reduces to pick frequency and there's no cube or weight constraint.
* **2-D only.** No rack levels, so golden-zone (waist-height) effects are ignored.
* **Travel time is linear in distance.** No acceleration, turning or cart handling. Pick time per line is a fixed constant.
* **Simulated waves.** Batches form within random 100-order waves, because the data has no timestamps or due times.
* **Assortment cut.** Only the top 2,000 SKUs are modelled. They cover 66% of order lines, so baskets are smaller (6.8 lines vs 10.1 in the raw data) and slow movers are missing.
* **Grocery e-commerce demand**, from a store-picking platform. Other warehouse types will show different concentration and affinity.
* **Static slotting.** Fitted once on training data, with no re-slotting as demand changes.
* The OR-Tools routes for large batches are near-optimal rather than proven optimal. Smaller routes are solved exactly.

## 8. Reproduce

```bash
pip install -r requirements.txt
```

Download the five CSVs listed in §2 into `data/raw/`. Then check them against the published checksums (optional):

```bash
cd data/raw && sha256sum -c SHA256SUMS && cd ../..
```

Run everything (about TBD_RUNTIME minutes on a 4-core laptop):

```bash
python -m src.run_all
```

Run the tests:

```bash
python -m pytest -q
```

All randomness is seeded: the customer sample (42), random slotting (0–4), waves (0) and the bootstrap (0). `python -m src.run_all --quick` runs a smaller tuning grid, TSP sample and sensitivity set. The walkthrough notebook (`notebooks/walkthrough.ipynb`) explains each step and reads the saved results.

## 9. Repository layout

```
src/
  data.py           load, sample customers, time-ordered split, top-2,000 assortment
  layout.py         warehouse geometry, aisle-walking distance, layout/heatmap drawing
  slotting.py       random, department, COI/ABC, affinity (and the first agglomerative design)
  routing.py        S-shape, largest gap, optimal (Held-Karp / OR-Tools), route geometry
  batching.py       waves, single / seed / Clarke-Wright batching, oversized-order split
  simulate.py       evaluate slotting x routing x batching -> distance and pick time
  tune_affinity.py  affinity hyper-parameters on a validation split of training orders
  explore.py        data exploration figures
  run_all.py        the whole pipeline
tests/              distance function, routing heuristics, batching
notebooks/walkthrough.ipynb
results/            figures/, tables/, summary.json, data_summary.json
data/raw/           put the Kaggle CSVs here (git-ignored); SHA256SUMS
```

## 10. Resume summary

TBD_RESUME

## References

* de Koster, R., Le-Duc, T., Roodbergen, K. J. (2007). Design and control of warehouse order picking: a literature review. *European Journal of Operational Research*, 182(2), 481–501.
* Hall, R. W. (1993). Distance approximations for routing manual pickers in a warehouse. *IIE Transactions*, 25(4), 76–87.
* Petersen, C. G. (1999). The impact of routing and storage policies on warehouse efficiency. *International Journal of Operations & Production Management*, 19(10), 1053–1064.
* Ratliff, H. D., Rosenthal, A. S. (1983). Order-picking in a rectangular warehouse: a solvable case of the traveling salesman problem. *Operations Research*, 31(3), 507–521.
* Tompkins, J. A., White, J. A., Bozer, Y. A., Tanchoco, J. M. A. (2010). *Facilities Planning*, 4th ed. Wiley.
* Clarke, G., Wright, J. W. (1964). Scheduling of vehicles from a central depot to a number of delivery points. *Operations Research*, 12(4), 568–581.
* Instacart (2017). The Instacart Online Grocery Shopping Dataset 2017. Accessed via Kaggle.
