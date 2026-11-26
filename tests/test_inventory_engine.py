import numpy as np
import pandas as pd
import pytest
from scipy import stats

from dispo_agent.config import load_config
from dispo_agent.data import weekly_open_hours
from dispo_agent.engine import DispoEngine
from dispo_agent.forecast import ForecastResult
from dispo_agent.inventory import (
    abc_classes,
    demand_quantile,
    expected_leftover,
    expected_shortfall,
    nb_params,
    nb_survival_matrix,
)


def test_nb_moments_match():
    n, p = nb_params(np.array([4.0]), np.array([3.0]))
    assert stats.nbinom.mean(n, p)[0] == pytest.approx(4.0)
    assert stats.nbinom.var(n, p)[0] == pytest.approx(9.0)


def test_survival_recursion_equals_scipy():
    m, s = np.array([0.5, 3.0, 25.0]), np.array([1.0, 2.5, 9.0])
    n, p = nb_params(m, s)
    sf = nb_survival_matrix(m, s, 80)
    ref = stats.nbinom.sf(np.arange(80)[None, :], n[:, None], p[:, None])
    assert np.abs(sf - ref).max() < 1e-10


def test_shortfall_and_leftover_monte_carlo():
    rng = np.random.default_rng(3)
    m, s, x = np.array([3.0, 10.0]), np.array([2.5, 5.0]), np.array([4, 8])
    n, p = nb_params(m, s)
    d = rng.negative_binomial(n[:, None], p[:, None], size=(2, 400_000))
    assert expected_shortfall(m, s, x) == pytest.approx(np.maximum(d - x[:, None], 0).mean(1), abs=0.02)
    assert expected_leftover(m, s, x) == pytest.approx(np.maximum(x[:, None] - d, 0).mean(1), abs=0.02)


def test_quantile_hits_service_level():
    m, s = np.array([5.0]), np.array([3.0])
    q = demand_quantile(m, s, 0.95)
    n, p = nb_params(m, s)
    assert stats.nbinom.cdf(q, n, p)[0] >= 0.95
    assert stats.nbinom.cdf(q - 1, n, p)[0] < 0.95


def test_abc_classes():
    rev = np.array([[80.0, 15.0, 4.0, 1.0]])
    assert list(abc_classes(rev)[0]) == ["A", "B", "C", "C"]


def test_opening_hours_parser():
    js = '{"openingTimes":[{"applicable_days":31,"periods":[{"startp":"06:00","endp":"22:00"}]},' \
         '{"applicable_days":96,"periods":[{"startp":"08:00","endp":"20:00"}]}]}'
    assert weekly_open_hours(js) == pytest.approx(5 * 16 + 2 * 12)
    assert np.isnan(weekly_open_hours("{}"))


@pytest.fixture
def tiny_engine():
    cfg = load_config()
    skus = pd.DataFrame({"product_id": [1, 2], "category": ["Coffee", "Bakery"], "unit_price": [3.0, 3.5],
                         "unit_margin": [2.1, 1.9], "unit_cost": [0.9, 1.6], "shelf_life": [10, 2],
                         "volume": [0.1, 1.0], "product_detail": ["latte", "croissant"]})
    abc = np.array([["A", "B"], ["A", "A"], ["C", "B"]])
    return cfg, DispoEngine(cfg, skus, abc, truck_capacity=np.array([3.0, 3.0, 3.0]))


@pytest.mark.parametrize("policy", ["topsis", "topsis_entropy", "marginal_value", "topsis_line", "pro_rata", "fifo"])
def test_allocation_respects_constraints(tiny_engine, policy):
    cfg, eng = tiny_engine
    fc = ForecastResult(mean=np.array([[5.0, 3.0], [8.0, 4.0], [2.0, 1.0]]),
                        sigma=np.array([[3.0, 2.0], [4.0, 2.5], [1.5, 1.0]]), method=np.array(["x", "x"]))
    on_hand = np.zeros((3, 2))
    plan = eng.plan(on_hand, fc, policy, supply_ratio=0.8)
    L = plan.lines
    assert (L["shipped"] <= L["need"]).all() and (L["shipped"] >= 0).all()
    shipped_k = np.bincount(L["k"], weights=L["shipped"], minlength=2)
    assert (shipped_k <= plan.supply + 1e-9).all()
    load = np.bincount(L["s"], weights=L["shipped"] * eng.volume[L["k"]], minlength=3)
    assert (load <= eng.truck_capacity + 1e-9).all()


def test_perishable_service_level_overrides_abc(tiny_engine):
    cfg, eng = tiny_engine
    assert eng.service[1, 0] == cfg["inventory"]["service_level"]["A"]       # coffee keeps the ABC level
    assert eng.service[1, 1] == pytest.approx(cfg["inventory"]["perishable_service_level"])
    eng.set_perishable_service("newsvendor")
    assert eng.service[1, 1] == pytest.approx(1.9 / 3.5)                      # margin / price


def test_apportion_distributes_full_supply():
    g = np.array([0, 0, 0, 1, 1])
    q = np.array([0.9, 0.9, 0.9, 1.5, 0.5])
    out = DispoEngine._apportion(g, q, np.array([2.7, 2.0]))
    assert out[:3].sum() == 2 and out[3:].sum() == 2
