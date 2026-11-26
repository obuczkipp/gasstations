"""Load and clean the three raw sources.

* Coffee_Shop_Sales.csv: real point-of-sale transactions (semicolon separated,
  decimal comma, dates as YYYY.MM.DD). `shop_csv.txt` is the same data
  tab-separated and is not needed.
* stations.csv: Tankerkoenig master data of German fuel stations.
* products.csv: coffee-bean catalogue with unit price and profit per unit. Used to
  derive a realistic margin for the "Coffee beans" category, for which the sales
  file has no cost information.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from dispo_agent.config import resolve

log = logging.getLogger(__name__)


def load_sales(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(resolve(cfg["data"]["sales"]), sep=";", decimal=",")
    df["date"] = pd.to_datetime(df["transaction_date"], format="%Y.%m.%d")
    df["revenue"] = df["transaction_qty"] * df["unit_price"]
    if df["transaction_qty"].le(0).any() or df["unit_price"].le(0).any():
        raise ValueError("Non-positive quantity or price in sales data")
    log.info("Sales: %d transactions, %s to %s", len(df), df["date"].min().date(), df["date"].max().date())
    return df


def bean_margin(cfg: dict) -> float:
    """Average profit share of the coffee-bean catalogue (Profit / Unit Price)."""
    p = pd.read_csv(resolve(cfg["data"]["products"]), encoding="utf-8-sig")
    return float((p["Profit"] / p["Unit Price"]).mean())


def build_sku_master(sales: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per product with price, category parameters and margin."""
    sku = (sales.groupby("product_id")
           .agg(category=("product_category", "first"), product_type=("product_type", "first"),
                product_detail=("product_detail", "first"), unit_price=("unit_price", "median"),
                revenue=("revenue", "sum"))
           .reset_index().sort_values("product_id").reset_index(drop=True))
    cats = cfg["categories"]
    unknown = set(sku["category"]) - set(cats)
    if unknown:
        raise ValueError(f"Categories missing from config: {unknown}")
    bm = bean_margin(cfg)
    sku["margin_rate"] = [cats[c]["margin"] if cats[c]["margin"] is not None else bm for c in sku["category"]]
    sku["unit_margin"] = sku["unit_price"] * sku["margin_rate"]
    sku["unit_cost"] = sku["unit_price"] - sku["unit_margin"]
    sku["shelf_life"] = [cats[c]["shelf_life_days"] for c in sku["category"]]
    sku["volume"] = [cats[c]["volume"] for c in sku["category"]]
    return sku


def weekly_open_hours(js: str) -> float:
    """Parse Tankerkoenig opening-times JSON into hours open per week.

    `applicable_days` is a bit mask (Mon=1, Tue=2, ... Sun=64, holidays=128).
    Only the seven weekday bits are counted. Empty JSON means "unknown" (NaN).
    """
    try:
        d = json.loads(js) if isinstance(js, str) else {}
    except json.JSONDecodeError:
        return np.nan
    if not d or not d.get("openingTimes"):
        return np.nan
    total = 0.0
    for ot in d["openingTimes"]:
        days = bin(int(ot["applicable_days"]) & 127).count("1")
        for p in ot.get("periods", []):
            h1, m1 = map(int, p["startp"].split(":")[:2])
            h2, m2 = map(int, p["endp"].split(":")[:2])
            dur = (h2 * 60 + m2 - h1 * 60 - m1) / 60
            total += days * (dur if dur > 0 else dur + 24)
    return float(min(total, 168.0))


def load_stations(cfg: dict) -> pd.DataFrame:
    st = pd.read_csv(resolve(cfg["data"]["stations"]))
    city = cfg["network"]["city"].lower()
    st = st[st["city"].astype(str).str.strip().str.lower() == city].copy()
    st = st.dropna(subset=["latitude", "longitude"])
    st["brand"] = st["brand"].fillna("").str.strip().replace("", "independent")
    st["weekly_hours"] = st["openingtimes_json"].map(weekly_open_hours)
    st.loc[st["weekly_hours"] <= 0, "weekly_hours"] = np.nan
    st["hours_imputed"] = st["weekly_hours"].isna()
    # Impute unknown opening hours with the brand median, then the city median.
    st["weekly_hours"] = st.groupby("brand")["weekly_hours"].transform(lambda s: s.fillna(s.median()))
    st["weekly_hours"] = st["weekly_hours"].fillna(st["weekly_hours"].median())
    st = st.reset_index(drop=True)
    log.info("Stations in %s: %d (%.0f%% with imputed opening hours)",
             cfg["network"]["city"], len(st), 100 * st["hours_imputed"].mean())
    return st[["uuid", "name", "brand", "street", "post_code", "city", "latitude", "longitude",
               "weekly_hours", "hours_imputed"]]
