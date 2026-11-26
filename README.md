# Dispo agent: TOPSIS-driven replenishment for a fuel-station shop network

![CI](https://github.com/obuczkipp/gasstations/actions/workflows/ci.yml/badge.svg)

An autonomous **replenishment ("dispo") agent** for 302 Berlin fuel-station shops. Every evening it does five things:

1. Forecasts tomorrow's demand for 80 products at every station.
2. Computes order-up-to levels.
3. Ranks competing deliveries with **TOPSIS** multi-criteria decision making when warehouse stock and truck space are short.
4. Writes the dispatch plan.
5. Raises alerts for a human planner.

A Claude tool-use layer lets the dispatcher ask about the plan in plain language: *"why did ST017 get only 4 lattes?"*,
*"what if the warehouse can only deliver 80%?"*.

```
real sales (149k POS transactions)  ─┐
German station master data (16.8k)  ─┼─► network ─► forecast ─► needs ─► TOPSIS ─► allocation ─► dispatch list
coffee-bean margins                 ─┘    (302)      (NB)       (R,S)    (units)   (supply+truck)   + alerts
                                                                                                   + LLM Q&A
```

## Key results (30 simulated days, June 2023)

| | Result |
|---|---|
| **TOPSIS vs. fair-share (pro-rata) allocation** | **+$15k to +$49k net margin per month** (+0.5% to +1.7%) and up to +1.4 pp fill rate across four shortage scenarios |
| **TOPSIS vs. naive FIFO allocation** | +$42k to +$60k per month. The worst-10% stations are served 7–10 pp better |
| **Perishables** | A simulated sweep finds the bakery service-level optimum at 75–85%. That is **+$86k per month vs. a 98% target**, and +$30k vs. the textbook newsvendor ratio (55%) |
| **Forecast** | Hierarchical top-down forecast, +1.9% bias in June. Station-level WAPE is 19.7%; line-level WAPE is 68.7%, against an irreducible noise floor of 52.1% |
| **Robustness** | With every weight perturbed by ±20%, **97.4%** of the units that receive stock stay the same (Spearman ρ = 0.993) |
| **Guard rails** | Lines above 3× forecast are held for approval. Alerts flag unserved A items, warehouse shortages, and *statistically significant* forecast drift |

Full tables: [`reports/experiments.md`](reports/experiments.md).

![Policy comparison](reports/figures/policy_comparison.png)

---

## 1. Data and network

| Source | Content | Use |
|---|---|---|
| `Coffee_Shop_Sales.csv` | 149,116 real POS transactions from 3 New York coffee shops, Jan–Jun 2023, 80 products | demand patterns, product mix, prices, trend |
| `stations.csv` | 16,846 German fuel stations (Tankerkönig): brand, coordinates, opening hours | the network: the **302 stations in Berlin** |
| `products.csv` | 48 coffee-bean SKUs with unit price and profit | margin of the *Coffee beans* category |

The station file has no sales, so **station demand is simulated from the real shop data**:

* **Archetype.** Each station inherits the demand pattern of the real shop with the closest location type, chosen by its distance to Berlin Mitte:
  * inner city → Lower Manhattan;
  * mixed urban → Hell's Kitchen;
  * outer districts → Astoria.
* **Size factor.** It combines a base scale (0.30 of a coffee shop), the brand (ARAL and Shell are larger), the opening hours (imputed by brand median for the 53% without data), and a log-normal idiosyncratic size.
* **Daily demand.** It is drawn from a **negative binomial** around the scaled real daily demand, because retail counts are overdispersed.

The trend, the product mix and the day-to-day pattern are real. Only the station-level volume and noise are synthetic.

![Network](reports/figures/network_map.png)

## 2. Forecasting

Every one of the 24,160 station × SKU series is forecast every day. Five methods are backtested on the last 4 weeks of May, and the
best per category is chosen by **scaled RMSE**:

| Method | Idea |
|---|---|
| seasonal naive | same weekday last week |
| moving average | mean of the last 28 days |
| trend MA | moving average × pooled growth rate ^ (14.5/28) |
| **top-down** (selected) | trend MA on the pooled archetype × SKU series × the station's share of archetype volume |
| weekday EWMA | exponential smoothing × a pooled weekday index |

Two findings shaped the model:

* **The source shops doubled their volume from January to June** (802 → 1,698 units/day), while weekday seasonality is only ±2%. A plain moving average therefore lags the trend by about two weeks.
* **WAPE selects biased models.** Absolute error is minimised by the *median*, and for small, right-skewed counts the median is below the mean. WAPE-based selection picked the moving average in every category, with a **−7% to −20% bias**. Inventory maths needs an unbiased mean, so selection uses RMSE, which is minimised by the mean.
* The selected hierarchical forecast has **+1.9% bias** in June. Station × SKU lines sell 2–3 units a day, so line-level WAPE is dominated by noise. Against the simulator's true mean (the "oracle") the floor is 52%; the forecast reaches 69%. At station level the WAPE is 20%.

The forecast uncertainty is the RMSE of one-step errors over the last 28 days, floored at the Poisson level √mean.

![Forecast](reports/figures/forecast_accuracy.png)

## 3. Inventory policy

* **Demand distribution.** Negative binomial with method-of-moments parameters. A normal approximation would put mass on negative demand and understate the right tail for small means. The expected shortfall E[(D−s)⁺] and the expected leftover E[(s−D)⁺] are computed *exactly* from the NB survival function. A pmf recursion makes this about 50× faster than calling `scipy` on a matrix, with an error below 10⁻¹².
* **Policy.** Periodic review, order-up-to (R, S), with daily review and overnight delivery. S is the NB quantile at the target service level.
* **ABC classes** by station revenue set the service levels: A 98%, B 95%, C 90%.
* **Perishables** (bakery, 2-day shelf life) are the exception:
  * A 98% target wastes **$207k of bakery per month**.
  * The single-period **newsvendor** critical ratio margin / price = 55% is too low, because a leftover gets a second selling day.
  * A simulated sweep (`dispo experiments`) finds a flat optimum between **75% and 85%**. The agent uses 85%, the higher-availability end of the plateau, at a 0.06% margin cost.

![Perishables](reports/figures/perishable_tuning.png)

## 4. TOPSIS allocation: the core of the agent

When the warehouse cannot cover tomorrow's network demand, or a station's truck slot is full, the needs compete.
TOPSIS (Hwang & Yoon, 1981) ranks the alternatives by their closeness to an ideal solution:

1. **Normalise.** r = x / ‖x‖ per criterion.
2. **Weight.** v = w · r.
3. **Ideal and anti-ideal.** A⁺ is the best value per criterion; A⁻ is the worst.
4. **Closeness.** C = d⁻ / (d⁺ + d⁻).

The criteria and their default weights (`configs/config.yaml`):

| Criterion | Direction | Weight |
|---|---|---|
| stockout risk P(D > stock) | benefit | 0.30 |
| margin at risk: P(D > stock) × unit margin | benefit | 0.30 |
| days of cover | cost | 0.15 |
| spoilage risk: P(unit expires unsold) × unit cost | cost | 0.15 |
| ABC importance | benefit | 0.10 |

### The design lesson: rank *unit increments*, not lines

The first version ranked whole station × SKU **lines**: the top line received its full need before the next got anything.
It **lost to a plain pro-rata split** in every scenario (−$3k to −$17k per month).

The reason is diminishing marginal value. The first unit sent to an empty shelf prevents a likely stockout; the fifth only
covers an unlikely peak.

The agent therefore ranks **"unit j of line i"**, with each criterion evaluated at the stock level *after* the previous units.
It then fills greedily in TOPSIS order under the supply and truck constraints. For a single resource and concave values,
this greedy marginal allocation is optimal (Gross, 1956); TOPSIS extends "value" to several criteria.

### Policy comparison (30 days, net margin vs. pro-rata)

| Policy | Supply 95%, trucks 130% | Supply 95%, trucks 105% | Supply 85%, trucks 130% | Supply 85%, trucks 105% |
|---|---|---|---|---|
| **TOPSIS, unit increments, expert weights** | **+$15,091** | +$49,289 | **+$20,012** | **+$28,936** |
| TOPSIS, unit increments, entropy weights | +$12,611 | **+$54,410** | +$17,896 | +$28,187 |
| Marginal economic value (single criterion) | +$10,649 | +$45,241 | +$17,830 | +$27,018 |
| TOPSIS on whole lines | −$17,476 | −$5,914 | −$9,291 | −$3,601 |
| Pro-rata (fair share, largest-remainder rounding) | 0 | 0 | 0 | 0 |
| FIFO (fixed station order) | −$39,373 | −$11,096 | −$22,407 | −$14,620 |

**Reading the table honestly:**

* Most of the gain over pro-rata comes from **marginal (unit-level) allocation**. The pure-margin policy captures 70–93% of it.
* TOPSIS adds a further +$2k to +$4k per month on top. The single-criterion rule is *myopic*: it values a unit only by tomorrow's sale, and misses that long-life stock sells later and that A items carry service commitments.
* **Entropy weights** perform about the same. But they put 78% of the weight on spoilage risk, because that criterion is 0 for most lines and large for a few. Entropy measures *variability*, not *importance*, so the agent keeps expert weights by default.
* **Pro-rata keeps the worst-10% station fill rate marginally higher** in two scenarios (by 0.4–0.5 pp). TOPSIS is not a free lunch on fairness.
* The criteria `stockout_risk` and `margin_at_risk` are correlated (Spearman ρ = 0.90), so stockout risk is partly counted twice. The sensitivity analysis shows the ranking is robust anyway.
* Known TOPSIS limitation: **rank reversal**. Adding or removing alternatives can reorder the others, because normalisation and the ideal points depend on the whole set. For one day's fixed set of candidates this does not matter.

![Sensitivity](reports/figures/topsis_sensitivity.png)

## 5. Simulation

A 30-day closed-loop simulation runs each policy. Each day:

1. **Morning:** the previous evening's shipment arrives.
2. **Day:** demand is filled FIFO from the oldest stock; unmet demand is lost.
3. **Night:** stock ages, and expired units are written off.

The agent only sees **sales**, not demand. When a station runs out, sales are *censored*, and the agent imputes
E[D | D ≥ sales] = s + E[(D−s)⁺] / P(D ≥ s).

The first version imputed max(sales, forecast) and missed days that started with an empty shelf. Within two weeks,
the observed bakery demand fell to **74% of true demand**. The agent's own drift alert flagged it (+23% bias), which is how the bug was found.
With the conditional expectation, the high-volume categories stay at 97–99% of true demand.

**Validation:** without constraints, A items reach a **97.5% fill rate against the 98% target**.

![Daily](reports/figures/daily_fill.png)

## 6. The agent

```
observe ─► forecast ─► plan (TOPSIS) ─► guard rails ─► alerts ─► write dispatch ─► brief / answer questions
```

* **Deterministic decisions.** The language model never produces quantities. It can only call tools that read the plan, explain a decision, or run a what-if. Every number it reports comes from a tool result.
* **Guard rails.**
  * Lines above 3× forecast are *held for approval* instead of shipped.
  * A-item lines with stockout risk above 50% that received nothing are escalated.
  * SKUs with more than 25% of network need unsupplied are flagged to the buyer.
  * Forecast drift needs |bias| > 15% **and** a significant tracking signal, |z| > 2, so noisy intermittent categories do not cause false alarms.
* **Tools:** `get_plan_summary`, `get_alerts`, `get_station`, `explain_line` (TOPSIS breakdown), `find_lines`, `what_if` (other supply ratio or weights).
* **LLM:** a Claude tool-use loop (`anthropic` SDK), active when `ANTHROPIC_API_KEY` is set. Without a key, a rule-based offline responder answers the same questions through the same tools. The loop is unit-tested with a fake client.

Example output, `dispo plan --date 2023-06-15`:

```
# Dispo briefing for delivery 2023-06-15
* 15,752 lines / 49,891 units to 302 stations (policy: topsis).
* Need coverage 61.2% overall, 63.0% for A items. Warehouse supply: 50,378 units.
* Mean truck utilisation 75%; 19 stations at full capacity.
* Held for approval: 442 units (47 lines above 3.0x forecast).
## Alerts
* [HIGH] 43 A-item lines with stockout risk > 50% received no stock.
* [MEDIUM] 58 SKUs have more than 25% of network need unsupplied. Buyer action needed.
* [MEDIUM] Flavours: 7-day forecast bias -43% (threshold +/-15%), tracking signal z = -47.3.
```

The drift alert is a true positive. In the source data Flavours did not sell at all from June 1 to 6, and when it came
back the 28-day average lagged behind. The bias is significant on true demand too (−46%).

`dispo explain --station ST017 --product 35` shows why a line got 4 of the 6 units it needed. Its first unit scores 0.62,
which puts it in the top 1.1% of all increments: stockout risk 0.90, zero spoilage risk, and A class.

## Run it

```bash
pip install -e ".[dev,llm]"
dispo plan --date 2023-06-15                              # evening cycle -> outputs/2023-06-15/
dispo explain --date 2023-06-15 --station ST017 --product 35
dispo chat --date 2023-06-15                              # Claude if ANTHROPIC_API_KEY is set, else offline
dispo chat --date 2023-06-15 --offline -q "alerts"
dispo experiments                                         # every table and figure in reports/ (~16 min)
pytest -q                                                 # 25 tests
```

Outputs per planning day:

* `dispatch_list.csv`
* `truck_manifests.csv`
* `held_for_approval.csv`
* `alerts.json`
* `summary.json`
* `briefing.md`

## Project structure

```
configs/config.yaml         every business parameter: margins, shelf lives, service levels, weights, thresholds
src/dispo_agent/
  data.py                   loading, cleaning, opening-hours parser, SKU master
  network.py                Berlin network, archetypes, NB demand simulation
  forecast.py               5 methods, backtest, RMSE selection, hierarchical top-down
  inventory.py              NB distribution maths, ABC/XYZ, order-up-to, decision criteria
  topsis.py                 TOPSIS, entropy weights, weight sensitivity
  engine.py                 needs, unit-increment TOPSIS allocation, baselines, pro-rata apportionment
  simulate.py               closed-loop simulation with FIFO ageing, waste, censored demand
  agent.py                  autonomous cycle, guard rails, alerts, tools, Claude loop, offline responder
  experiments.py, plots.py  reproducible reports
  cli.py                    `dispo` command
tests/                      TOPSIS properties, NB maths vs. scipy and Monte Carlo, constraint checks, agent and LLM loop
```

## Limitations and next steps

* **Station demand is simulated** from three New York shops. The structure (stations = scaled archetypes) favours the top-down forecast. On real station data, station-specific product mixes must be validated.
* **Intermittent categories** (beans, merchandise; the source shops have multi-day zero-sale blocks) are still under-forecast after a gap. The drift alert catches this, but a Croston-type model would be the proper fix.
* **No transport cost or routing.** Truck capacity is a per-station slot. A vehicle-routing layer would be the next step.
* **Weights are expert-set.** They could be calibrated by simulation, or elicited with AHP pairwise comparisons from the planners.
