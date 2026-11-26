"""Build the simulated fuel-station shop network.

Why simulation, and how it stays grounded in real data
-------------------------------------------------------
The real sales come from three New York coffee shops; the station file has no
sales. We therefore *transfer* the real demand patterns onto the 302 Berlin
fuel stations:

1. Each station is assigned an **archetype**: the real shop whose location type
   is closest (inner city -> Lower Manhattan, mixed urban -> Hell's Kitchen,
   outer districts -> Astoria), using the distance to the city centre.
2. A **station size factor** scales the archetype's real daily demand per
   product. It combines a base scale (a station shop is smaller than a coffee
   shop), brand (large networks have more traffic), weekly opening hours, and a
   log-normal idiosyncratic size.
3. Daily station demand is drawn from a **negative binomial** distribution
   around that mean, with an extra station-specific day-level noise. Retail
   demand is overdispersed (variance > mean), which a Poisson model would
   understate.

The seasonality (weekday, monthly trend), the product mix, and the correlation
between products all come from the real transactions. Only the station-level
volume and noise are synthetic. This is stated in the README.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dispo_agent.data import build_sku_master, load_sales, load_stations

log = logging.getLogger(__name__)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


@dataclass
class Network:
    stations: pd.DataFrame          # S rows
    skus: pd.DataFrame              # K rows
    dates: pd.DatetimeIndex         # T days
    demand: np.ndarray              # (S, K, T) integer units
    archetype_demand: np.ndarray    # (3, K, T) real shop demand
    archetypes: list[str] = field(default_factory=list)
    expected: np.ndarray | None = None   # (S, K, T) true mean used by the simulator (oracle)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.demand.shape

    def day_index(self, date) -> int:
        return int(self.dates.get_loc(pd.Timestamp(date)))


def archetype_daily_demand(sales: pd.DataFrame, skus: pd.DataFrame, dates: pd.DatetimeIndex,
                           archetypes: list[str]) -> np.ndarray:
    q = sales.groupby(["store_location", "product_id", "date"])["transaction_qty"].sum()
    out = np.zeros((len(archetypes), len(skus), len(dates)))
    k_index = {pid: i for i, pid in enumerate(skus["product_id"])}
    t_index = {d: i for i, d in enumerate(dates)}
    a_index = {a: i for i, a in enumerate(archetypes)}
    for (loc, pid, d), v in q.items():
        out[a_index[loc], k_index[pid], t_index[d]] = v
    return out


def build_network(cfg: dict) -> Network:
    ncfg = cfg["network"]
    rng = np.random.default_rng(ncfg["seed"])
    sales = load_sales(cfg)
    skus = build_sku_master(sales, cfg)
    stations = load_stations(cfg)
    dates = pd.date_range(sales["date"].min(), sales["date"].max(), freq="D")
    archetypes = [r[2] for r in ncfg["archetype_rings_km"]]
    arche = archetype_daily_demand(sales, skus, dates, archetypes)

    # 1. archetype by distance ring
    c_lat, c_lon = ncfg["centre"]
    stations["dist_centre_km"] = haversine_km(c_lat, c_lon, stations["latitude"], stations["longitude"])
    arche_id = np.zeros(len(stations), dtype=int)
    for i, (lo, hi, _) in enumerate(ncfg["archetype_rings_km"]):
        arche_id[(stations["dist_centre_km"] >= lo) & (stations["dist_centre_km"] < hi)] = i
    stations["archetype"] = [archetypes[i] for i in arche_id]

    # 2. size factor
    bf = ncfg["brand_factor"]
    brand = stations["brand"].map(lambda b: bf.get(b, bf["default"])).to_numpy()
    hours = np.sqrt(stations["weekly_hours"].to_numpy() / stations["weekly_hours"].median())
    idio = rng.lognormal(mean=-0.5 * ncfg["size_sigma"] ** 2, sigma=ncfg["size_sigma"], size=len(stations))
    stations["size_factor"] = ncfg["base_scale"] * brand * hours * idio

    # 3. negative-binomial daily demand around the scaled archetype mean
    S, K, T = len(stations), len(skus), len(dates)
    day_noise = rng.lognormal(-0.5 * ncfg["daily_noise_cv"] ** 2, ncfg["daily_noise_cv"], size=(S, 1, T))
    mean = arche[arche_id] * stations["size_factor"].to_numpy()[:, None, None] * day_noise
    r = ncfg["nb_dispersion"]
    p = r / (r + np.maximum(mean, 1e-9))
    demand = rng.negative_binomial(r, p).astype(np.int32)
    demand[mean < 1e-9] = 0

    stations.insert(0, "station_id", [f"ST{i:03d}" for i in range(S)])
    log.info("Network: %d stations x %d SKUs x %d days, mean %.0f units/station/day",
             S, K, T, demand.sum(axis=1).mean())
    return Network(stations=stations, skus=skus, dates=dates, demand=demand,
                   archetype_demand=arche, archetypes=archetypes, expected=mean.astype(np.float32))
