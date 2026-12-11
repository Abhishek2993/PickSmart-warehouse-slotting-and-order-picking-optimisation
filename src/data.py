"""Data loading, sampling and train/test split for the Instacart Market Basket data.

Pipeline (all steps seeded and deterministic):

1. **Customer sample.** Customers are shuffled with a fixed seed and taken in that
   order until their *prior* orders reach the target (default ~50,000 orders after
   filtering). Sampling whole customers keeps each customer's order history intact,
   which the time-ordered split needs.
2. **Time-ordered hold-out.** Instacart ``order_id`` values are *not* chronological
   (they rise with ``order_number`` for only ~2% of customers), and there is no
   absolute timestamp. The only order sequence is each customer's ``order_number``.
   So for every sampled customer the **last 20% of their orders** (rounded, at
   least one) become the test set and the earlier ones the training set.
3. **Assortment (top-N SKUs).** The warehouse stocks the N SKUs that appear in the
   most prior orders, counted over the whole prior table *minus the sampled test
   orders*, so no test order influences any decision. Order lines for other
   SKUs are dropped, along with orders left with no lines. This is a modelling
   simplification: the top 2,000 SKUs cover ~66% of all prior order lines.

Slotting strategies only ever see ``split == "train"`` lines.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

RAW_FILES = ["orders.csv", "order_products__prior.csv", "products.csv", "aisles.csv", "departments.csv"]


@dataclass
class Dataset:
    lines: pd.DataFrame   # order_id, sku (0..N-1), user_id, order_number, split
    skus: pd.DataFrame    # sku, product_id, product_name, aisle_id, aisle, department_id, department, train_orders
    info: dict

    def orders(self, split: str) -> list[np.ndarray]:
        """List of SKU-index arrays, one per order, for the given split (sorted by order_id)."""
        d = self.lines[self.lines.split == split]
        return [g.to_numpy() for _, g in d.groupby("order_id", sort=True)["sku"]]


def check_raw(raw: Path = RAW) -> None:
    missing = [f for f in RAW_FILES if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw files in {raw}: {missing}. Download the Instacart Market Basket "
            "Analysis data from Kaggle (see README 'Data') and place the CSVs in data/raw/.")


def load_raw(raw: Path = RAW):
    """Load the raw tables with compact dtypes. ~3 s with pyarrow."""
    import pyarrow.csv as pc

    check_raw(raw)
    op = pc.read_csv(raw / "order_products__prior.csv",
                     convert_options=pc.ConvertOptions(include_columns=["order_id", "product_id"])).to_pandas()
    op = op.astype({"order_id": "int32", "product_id": "int32"})
    orders = pd.read_csv(raw / "orders.csv", usecols=["order_id", "user_id", "eval_set", "order_number"],
                         dtype={"order_id": "int32", "user_id": "int32", "order_number": "int16"})
    products = pd.read_csv(raw / "products.csv")
    aisles = pd.read_csv(raw / "aisles.csv")
    departments = pd.read_csv(raw / "departments.csv")
    return op, orders, products, aisles, departments


def build_dataset(n_orders: int = 50_000, n_skus: int = 2_000, test_frac: float = 0.2,
                  seed: int = 42, raw: Path = RAW, cache: bool = True) -> Dataset:
    tag = f"n{n_orders}_k{n_skus}_t{int(test_frac * 100)}_s{seed}"
    lines_p, skus_p = PROCESSED / f"lines_{tag}.parquet", PROCESSED / f"skus_{tag}.parquet"
    if cache and lines_p.exists() and skus_p.exists():
        lines, skus = pd.read_parquet(lines_p), pd.read_parquet(skus_p)
        info_p = PROCESSED / f"info_{tag}.json"
        extra = pd.read_json(info_p, typ="series").to_dict() if info_p.exists() else {}
        return Dataset(lines, skus, _info(lines, skus, extra))

    op, orders, products, aisles, departments = load_raw(raw)
    prior = orders[orders.eval_set == "prior"].drop(columns="eval_set")

    # share of prior orders that keep >=1 line after the assortment filter (~0.955 for top 2000);
    # used only to size the customer sample so the *filtered* count lands near n_orders.
    keep_rate = 0.955 if n_skus == 2000 else 1.0

    # 1. customer sample
    rng = np.random.default_rng(seed)
    users = prior.user_id.unique()
    users = users[rng.permutation(len(users))]
    per_user = prior.groupby("user_id").size().reindex(users).to_numpy()
    n_users = int(np.searchsorted(np.cumsum(per_user), n_orders / keep_rate) + 1)
    sample = prior[prior.user_id.isin(users[:n_users])].copy()

    # 2. time-ordered split within each customer
    sample = sample.sort_values(["user_id", "order_number"])
    n_u = sample.groupby("user_id").order_number.transform("size")
    rank = sample.groupby("user_id").cumcount()  # 0 = first order
    n_test = np.maximum(1, np.round(test_frac * n_u)).astype(int)
    sample["split"] = np.where(rank >= n_u - n_test, "test", "train")

    # 3. assortment from all prior lines except sampled test orders
    test_ids = sample.loc[sample.split == "test", "order_id"]
    counts = op.loc[~op.order_id.isin(test_ids), "product_id"].value_counts()
    top = counts.index[:n_skus].to_numpy()
    coverage = counts.iloc[:n_skus].sum() / counts.sum()

    lines = op[op.order_id.isin(sample.order_id) & op.product_id.isin(top)]
    lines = lines.merge(sample, on="order_id")
    raw_sample_lines = int(op.order_id.isin(sample.order_id).sum())

    # SKU index: 0..N-1 by descending training pick frequency (ties -> product_id)
    train_freq = lines[lines.split == "train"].product_id.value_counts().reindex(top, fill_value=0)
    sku_tbl = (pd.DataFrame({"product_id": top, "train_orders": train_freq.to_numpy()})
               .sort_values(["train_orders", "product_id"], ascending=[False, True]).reset_index(drop=True))
    sku_tbl["sku"] = np.arange(len(sku_tbl), dtype="int32")
    sku_tbl = (sku_tbl.merge(products, on="product_id").merge(aisles, on="aisle_id")
               .merge(departments, on="department_id").sort_values("sku").reset_index(drop=True))
    lines = lines.merge(sku_tbl[["product_id", "sku"]], on="product_id")
    lines = lines[["order_id", "sku", "user_id", "order_number", "split"]].sort_values(["order_id", "sku"])
    lines = lines.reset_index(drop=True)
    sku_tbl = sku_tbl[["sku", "product_id", "product_name", "aisle_id", "aisle", "department_id",
                       "department", "train_orders"]]

    extra = {"assortment_line_coverage_all_prior": float(coverage),
             "sampled_customers": n_users,
             "sampled_orders_before_filter": int(len(sample)),
             "sample_line_coverage": float(len(lines) / raw_sample_lines)}
    if cache:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        lines.to_parquet(lines_p, index=False)
        sku_tbl.to_parquet(skus_p, index=False)
        pd.Series(extra).to_json(PROCESSED / f"info_{tag}.json")
    return Dataset(lines, sku_tbl, _info(lines, sku_tbl, extra))


def _info(lines: pd.DataFrame, skus: pd.DataFrame, extra: dict | None) -> dict:
    o = lines.groupby("order_id").agg(split=("split", "first"), n=("sku", "size"))
    info = {
        "orders": len(o),
        "train_orders": int((o.split == "train").sum()),
        "test_orders": int((o.split == "test").sum()),
        "lines": len(lines),
        "skus": len(skus),
        "customers": int(lines.user_id.nunique()),
        "mean_lines_per_order": float(o.n.mean()),
        "median_lines_per_order": float(o.n.median()),
    }
    info.update(extra or {})
    return info


if __name__ == "__main__":
    ds = build_dataset(cache=False)
    for k, v in ds.info.items():
        print(f"{k:40s} {v}")


def validation_split(ds: Dataset, frac: float = 0.2) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split TRAINING orders the same way as train/test (each customer's last ``frac`` of their
    training orders = validation). Used only to tune hyper-parameters; the test set is untouched."""
    d = ds.lines[ds.lines.split == "train"]
    o = d.groupby("order_id").agg(user_id=("user_id", "first"), order_number=("order_number", "first"))
    o = o.sort_values(["user_id", "order_number"])
    n_u = o.groupby("user_id").order_number.transform("size")
    rank = o.groupby("user_id").cumcount()
    n_val = np.maximum(1, np.round(frac * n_u)).astype(int)
    is_val = (rank >= n_u - n_val) & (n_u > 1)
    val_ids = set(o.index[is_val])
    groups = {k: g.to_numpy() for k, g in d.groupby("order_id", sort=True)["sku"]}
    fit = [v for k, v in groups.items() if k not in val_ids]
    val = [v for k, v in groups.items() if k in val_ids]
    return fit, val
