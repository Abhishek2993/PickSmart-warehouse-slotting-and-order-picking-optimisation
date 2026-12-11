# PickSmart: warehouse slotting and order-picking optimisation

**How much walking can a picker-to-parts warehouse save through better slotting (which SKU goes in which slot), routing and order batching, measured on orders the methods have never seen?**

PickSmart builds a parallel-aisle warehouse model, fills it with the 2,000 fastest-moving SKUs from the public [Instacart Market Basket](https://www.kaggle.com/competitions/instacart-market-basket-analysis) dataset, fits four slotting strategies on past orders, and simulates picking the *later* orders under three routing methods and three batching policies.

### Headline (10,144 held-out test orders)

| Comparison (same routing and batching: largest gap + Clarke-Wright, 20-line cart) | Travel distance per order | Reduction |
|---|---|---|
| Random slotting (mean of 5 seeds) → **affinity slotting** | 216.1 m → **161.0 m** | **−25.5% vs random** |
| Store-like department layout → **affinity slotting** | 193.9 m → **161.0 m** | **−17.0% vs department layout** |

With single-order picking, a paired bootstrap over test orders (orders of ≤ 20 lines, 2,000 resamples) gives affinity **−25.3% vs random (95% CI −25.0 to −25.7)** and **−17.1% vs the department layout (−16.6 to −17.5)** under largest-gap routing. Pick time per order (walking at 1 m/s plus 10 s per line) falls **19.1% vs random and 12.4% vs department** in the batched setting, because per-line handling time is unchanged.

Changing routing and batching as well, the plain setup (department layout, S-shape routing, one order per tour) walks **375.0 m** per order. The best setup (affinity, largest gap, Clarke-Wright batching) walks **161.0 m: 57% less**. Most of that comes from batching (~40%) and routing (~15%), not from slotting.

**An honest caveat about affinity.** Most of affinity's gain comes from storing the fastest movers *together in a few central aisles*. A frequency-only control with the same aisle layout gets most of it. Grouping co-picked SKUs adds **0.2–3.9%** on top, depending on routing (see the ablation row in §5).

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
11. [Author](#author)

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

| Quantity | Value |
|---|---|
| Orders (train / test) | 49,817 (39,673 / 10,144; 20.4% held out) |
| Customers | 3,264 |
| Order lines in the 2,000-SKU assortment | 339,622: mean 6.8, median 5, max 49 per order |
| Share of all Instacart prior lines covered by the 2,000 SKUs | 66.0% |
| Top 20% of SKUs → share of training picks | 60.6% (top 5% → 35.1%) |
| Train vs test pick-frequency rank correlation (Spearman) | 0.87 (86.5% of top-200 SKUs shared) |

<p float="left">
  <img src="results/figures/01_pareto.png" width="48%"/>
  <img src="results/figures/01_train_test_stability.png" width="40%"/>
</p>

Demand is **concentrated** (a classic ABC curve) and **stable** from training to test orders. Frequency-based slotting needs both: if the fast movers changed from month to month, a layout fitted on past orders wouldn't help future ones. Produce and dairy/eggs alone make up 61% of picks (`results/figures/01_departments.png`). A store-like layout spreads them across many aisles, which is why it is a weak "current state".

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

### 5.1 Main table (average per order)

Pick time = distance ÷ 1.0 m/s + 10 s × lines. Reductions are within the same routing and batching. Random = mean of 5 seeds; its seed-to-seed standard deviation is only 0.8–3.0 m per order (`results/tables/main_results_by_seed.csv`).

| Routing | Batching | Slotting | Distance / order (m) | Pick time / order (s) | vs random | vs department |
|:--|:--|:--|--:|--:|:--|:--|
| S-shape | Single order | Random | 430.0 | 502 | – | +14.7% |
| S-shape | Single order | Department | 375.0 | 447 | −12.8% | – |
| S-shape | Single order | COI / ABC | 347.5 | 420 | −19.2% | −7.3% |
| S-shape | Single order | *Ablation: frequency by aisle* | *312.9* | *385* | *−27.2%* | *−16.6%* |
| S-shape | Single order | **Affinity** | **310.3** | **382** | **−27.8%** | **−17.3%** |
| S-shape | Seed batching | Random | 275.6 | 348 | – | +14.9% |
| S-shape | Seed batching | Department | 239.8 | 312 | −13.0% | – |
| S-shape | Seed batching | COI / ABC | 226.7 | 299 | −17.7% | −5.5% |
| S-shape | Seed batching | *Ablation: frequency by aisle* | *201.7* | *274* | *−26.8%* | *−15.9%* |
| S-shape | Seed batching | **Affinity** | **201.2** | **273** | **−27.0%** | **−16.1%** |
| S-shape | Clarke-Wright | Random | 269.5 | 342 | – | +16.1% |
| S-shape | Clarke-Wright | Department | 232.2 | 304 | −13.8% | – |
| S-shape | Clarke-Wright | COI / ABC | 218.5 | 291 | −18.9% | −5.9% |
| S-shape | Clarke-Wright | *Ablation: frequency by aisle* | *193.1* | *265* | *−28.3%* | *−16.8%* |
| S-shape | Clarke-Wright | **Affinity** | **192.4** | **265** | **−28.6%** | **−17.1%** |
| Largest gap | Single order | Random | 357.5 | 430 | – | +11.1% |
| Largest gap | Single order | Department | 321.8 | 394 | −10.0% | – |
| Largest gap | Single order | COI / ABC | 280.6 | 353 | −21.5% | −12.8% |
| Largest gap | Single order | *Ablation: frequency by aisle* | *274.8* | *347* | *−23.1%* | *−14.6%* |
| Largest gap | Single order | **Affinity** | **266.6** | **339** | **−25.4%** | **−17.2%** |
| Largest gap | Seed batching | Random | 228.3 | 300 | – | +10.7% |
| Largest gap | Seed batching | Department | 206.2 | 278 | −9.6% | – |
| Largest gap | Seed batching | COI / ABC | 181.9 | 254 | −20.3% | −11.8% |
| Largest gap | Seed batching | *Ablation: frequency by aisle* | *181.9* | *254* | *−20.3%* | *−11.8%* |
| Largest gap | Seed batching | **Affinity** | **174.8** | **247** | **−23.4%** | **−15.2%** |
| Largest gap | Clarke-Wright | Random | 216.1 | 288 | – | +11.4% |
| Largest gap | Clarke-Wright | Department | 193.9 | 266 | −10.3% | – |
| Largest gap | Clarke-Wright | COI / ABC | 168.4 | 241 | −22.1% | −13.2% |
| Largest gap | Clarke-Wright | *Ablation: frequency by aisle* | *167.5* | *240* | *−22.5%* | *−13.6%* |
| Largest gap | Clarke-Wright | **Affinity** | **161.0** | **233** | **−25.5%** | **−17.0%** |

(Generated file: `results/tables/main_results.md`. COI and the ablation under largest gap + seed batching differ in the third decimal place: 181.90 vs 181.92 m.)

![Reduction vs random](results/figures/04_reduction_vs_random.png)

### 5.2 What the table says

1. **Slotting:** affinity cuts travel by **23–29% vs random** and **15–17% vs the department layout** in every routing × batching combination. COI saves 18–22% vs random.
2. **Why affinity beats COI** (by 4–5% with largest gap, 11–12% with S-shape): COI puts fast movers in the slots nearest the depot, which forms a diamond around it spread over ~8 aisles (heatmaps below). Affinity concentrates them in ~3 aisles. Its average pick-to-depot distance is actually *higher* (33.7 m vs 31.6 m), but pickers enter fewer aisles, and aisle entries dominate route length under traversal-type routing. This matches Petersen (1999), who found within-aisle storage beats diagonal storage under traversal-type routing.
3. **Co-picking adds a little on top.** The ablation (same aisle layout, no co-occurrence) recovers most of the gain. Grouping co-picked SKUs adds 3.0–3.9% under largest gap and only 0.2–0.8% under S-shape.
4. **Batching** has the biggest effect: Clarke-Wright cuts travel per order by **~40%** vs single-order picking (35% for seed batching), at ~2.5 orders per 20-line cart. The slotting gains survive batching almost unchanged.
5. **Routing:** largest gap is 14–19% shorter than S-shape for single orders.
6. **Travel is 69–86% of modelled pick time**, so a 25% travel saving becomes a 19–21% pick-time saving.

![Heatmaps](results/figures/03_heatmaps.png)

### 5.3 Optimal routing on a sample

290 single orders (a random 300 minus the ten over 20 lines) and the ~115 Clarke-Wright tours built from 300 orders. Random = seed 0 here. Optimal = exact Held–Karp for ≤ 12 stops, otherwise OR-Tools (0.5 s, near-optimal). Source: `results/tables/routing_sample.csv`.

| Batching | Slotting | S-shape | Largest gap | Optimal | Optimal vs largest gap |
|---|---|--:|--:|--:|--:|
| Single | Random (seed 0) | 420.1 | 348.4 | 331.7 | −4.8% |
| Single | Department | 365.5 | 310.5 | 291.4 | −6.1% |
| Single | COI / ABC | 346.4 | 278.4 | 244.9 | −12.0% |
| Single | Affinity | 305.7 | 259.9 | **233.1** | −10.3% |
| Clarke-Wright | Random (seed 0) | 274.5 | 212.8 | 206.1 | −3.1% |
| Clarke-Wright | Department | 233.5 | 183.6 | 174.7 | −4.9% |
| Clarke-Wright | COI / ABC | 226.2 | 165.2 | 155.5 | −5.8% |
| Clarke-Wright | Affinity | 196.6 | 157.8 | **147.5** | −6.5% |

Optimal routes are 3–12% shorter than largest gap and 20–31% shorter than S-shape. **The slotting ranking doesn't change under optimal routing**: affinity is 29.7% below random and 20.0% below department for single orders. Optimal routing gains *more* on good layouts, where picks cluster near the front and a smart route can exploit it.

### 5.4 One batch, four ways

A sample batch chosen without reference to any slotting (first-fit over wave 0: 2 orders, 20 SKUs). Under random slotting it needs **965 m** (S-shape) / **650 m** (optimal). Under affinity slotting it needs **644 m** / **487 m**.

![Route](results/figures/05_route.png)

## 6. Sensitivity

Strategies were re-fitted for each warehouse (same training orders, same affinity parameters; nothing re-tuned). Largest-gap routing. Source: `results/tables/sensitivity.csv`.

| Case | Batching | Random (m) | Department | COI / ABC | Affinity |
|---|---|--:|--:|--:|--:|
| Base 20 aisles × 100 slots, cart 20 | Clarke-Wright | 216.1 | −10.3% | −22.1% | **−25.5%** |
| Long 10 × 200 (100 m aisles), cart 20 | Clarke-Wright | 268.4 | −11.9% | −21.4% | **−22.8%** |
| Wide 40 × 50 (25 m aisles), cart 20 | Clarke-Wright | 219.5 | −8.7% | −24.1% | **−26.0%** |
| Base, cart 10 | Clarke-Wright | 308.7 | −10.2% | −21.3% | **−25.8%** |
| Base, cart 40 | Clarke-Wright | 147.5 | −10.4% | −22.0% | **−24.9%** |
| Long 10 × 200, cart 20 | Single order | 451.2 | −10.1% | −18.2% | **−20.3%** |
| Wide 40 × 50, cart 20 | Single order | 396.6 | −9.9% | −28.2% | **−30.0%** |

(Percentages are reductions vs random in the same row.)

![Sensitivity](results/figures/06_sensitivity.png)

* **The gain holds** across shapes and cart sizes: affinity saves 20–30% vs random and stays ahead of COI everywhere. Its lead over COI shrinks in the long, narrow warehouse (1.8% with batching). There, a whole aisle holds 200 SKUs, so the "few aisles" effect is weaker. The affinity parameters weren't re-tuned for the other shapes.
* **The department baseline is not cherry-picked.** Over 20 random department orders the department layout ranges from 311.0 to 336.4 m per order (largest gap, single order). The by-id order used in the main table scores 321.8 m, close to the median of 322.2 m (`results/tables/sensitivity_department_order.csv`).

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

Run everything (about 35 minutes on a 4-core laptop):

```bash
python -m src.run_all
```

Run the tests:

```bash
python -m pytest -q
```

All randomness is seeded: the customer sample (42), random slotting (0–4), waves (0) and the bootstrap (0). One caveat: OR-Tools is time-limited (0.5 s per tour), so the *batched* rows of the optimal-routing sample (§5.3) can differ slightly between machines. Every other number, including all of §5.1 and §6, is deterministic. `python -m src.run_all --quick` runs a smaller tuning grid, TSP sample and sensitivity set. The walkthrough notebook (`notebooks/walkthrough.ipynb`) explains each step and reads the saved results.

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

> **PickSmart: warehouse slotting and order-picking optimisation** (Python, OR-Tools). Simulated a 2,000-SKU parallel-aisle warehouse on 50k Instacart orders (time-ordered 80/20 split). An affinity-based slotting algorithm cut picker travel by **25.5% vs random slotting and 17.0% vs a store-like department layout** on held-out orders.
> Compared S-shape, largest-gap and exact/OR-Tools TSP routing with Clarke-Wright and seed batching (−40% travel per order). Validated with tests, bootstrap CIs, an ablation and warehouse-shape/cart-capacity sensitivity; fully reproducible with one command.

Every number above comes from `results/` (headline: largest-gap routing + Clarke-Wright batching, 20-line cart).

## Author

**[Abhishek2993](https://github.com/Abhishek2993)**: design, implementation and analysis.

## References

* de Koster, R., Le-Duc, T., Roodbergen, K. J. (2007). Design and control of warehouse order picking: a literature review. *European Journal of Operational Research*, 182(2), 481–501.
* Hall, R. W. (1993). Distance approximations for routing manual pickers in a warehouse. *IIE Transactions*, 25(4), 76–87.
* Petersen, C. G. (1999). The impact of routing and storage policies on warehouse efficiency. *International Journal of Operations & Production Management*, 19(10), 1053–1064.
* Ratliff, H. D., Rosenthal, A. S. (1983). Order-picking in a rectangular warehouse: a solvable case of the traveling salesman problem. *Operations Research*, 31(3), 507–521.
* Tompkins, J. A., White, J. A., Bozer, Y. A., Tanchoco, J. M. A. (2010). *Facilities Planning*, 4th ed. Wiley.
* Clarke, G., Wright, J. W. (1964). Scheduling of vehicles from a central depot to a number of delivery points. *Operations Research*, 12(4), 568–581.
* Instacart (2017). The Instacart Online Grocery Shopping Dataset 2017. Accessed via Kaggle.
