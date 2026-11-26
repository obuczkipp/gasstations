# Experiment results

Network: 302 stations x 80 SKUs. Simulation: 2023-06-01 to 2023-06-30.

## 1. Forecast model selection (backtest, last 4 weeks of May)

Method chosen per category by scaled RMSE:

| category | method | wape | bias | rmse_scaled |
|---|---|---|---|---|
| Bakery | top_down | 81.3% | +1.0% | 1.121 |
| Branded | top_down | 164.7% | -9.1% | 3.270 |
| Coffee | top_down | 65.6% | +4.0% | 0.883 |
| Coffee beans | top_down | 166.7% | -10.5% | 3.375 |
| Drinking Chocolate | top_down | 64.6% | +4.5% | 0.869 |
| Flavours | top_down | 95.6% | -9.5% | 1.326 |
| Loose Tea | top_down | 170.3% | -10.6% | 3.465 |
| Packaged Chocolate | top_down | 177.4% | +1.4% | 3.331 |
| Tea | top_down | 64.4% | +4.3% | 0.859 |

Bias by method. WAPE-based selection would have picked the downward-biased moving average:

| category | moving_average | seasonal_naive | top_down | trend_ma |
|---|---|---|---|---|
| Bakery | -10.2% | -3.7% | +1.0% | +1.0% |
| Branded | -19.1% | -12.9% | -9.1% | -9.1% |
| Coffee | -7.5% | -2.1% | +4.0% | +4.0% |
| Coffee beans | -20.4% | -12.2% | -10.5% | -10.5% |
| Drinking Chocolate | -7.1% | -0.9% | +4.5% | +4.5% |
| Flavours | -19.5% | -9.1% | -9.5% | -9.5% |
| Loose Tea | -20.5% | -13.5% | -10.6% | -10.6% |
| Packaged Chocolate | -9.8% | -7.9% | +1.4% | +1.4% |
| Tea | -7.2% | -1.4% | +4.3% | +4.3% |

## 2. Out-of-sample accuracy, June (rolling one-step forecasts)

| category | method | wape | oracle_wape | bias |
|---|---|---|---|---|
| Bakery | top_down | 79.5% | 63.7% | +2.1% |
| Branded | top_down | 174.1% | 94.3% | +6.9% |
| Coffee | top_down | 62.6% | 49.0% | +1.3% |
| Coffee beans | top_down | 179.2% | 110.0% | +4.3% |
| Drinking Chocolate | top_down | 61.4% | 49.5% | +1.3% |
| Flavours | top_down | 107.7% | 49.0% | +2.6% |
| Loose Tea | top_down | 180.7% | 117.7% | +3.4% |
| Packaged Chocolate | top_down | 171.6% | 121.0% | -6.0% |
| Tea | top_down | 61.9% | 49.5% | +2.5% |

Totals: line_wape = 68.7%, line_oracle_wape = 52.1%, station_total_wape = 19.7%, network_sku_wape = 26.9%, bias = 1.9%. The oracle uses the simulator's true mean, so its WAPE is the irreducible noise floor.

## 3. Perishable service level (unconstrained network)

Single-period newsvendor critical ratio for bakery: 55%.

| service_level | net_margin_k | waste_k | fill_rate |
|---|---|---|---|
| 55% | 3,094.4 | 23.5 | 92.2% |
| 65% | 3,113.3 | 35.1 | 93.2% |
| 75% | 3,126.1 | 53.9 | 94.2% |
| 85% | 3,124.1 | 86.8 | 95.2% |
| 90% | 3,108.4 | 118.0 | 95.7% |
| 95% | 3,065.3 | 176.7 | 96.2% |
| 98% | 3,038.6 | 206.6 | 96.3% |

## 4. Policy comparison (30 days)

| scenario | policy | fill_rate | a_fill_rate | station_fill_p10 | net_margin_k | waste_k | truck_util |
|---|---|---|---|---|---|---|---|
| Unconstrained | topsis | 95.2% | 97.5% | 93.9% | 3,124.1 | 86.8 | 0.0% |
| Supply 95%, trucks 130% | topsis | 90.5% | 94.2% | 88.0% | 3,017.4 | 56.2 | 71.1% |
| Supply 95%, trucks 130% | topsis_entropy | 90.5% | 94.1% | 88.1% | 3,014.9 | 56.7 | 70.9% |
| Supply 95%, trucks 130% | marginal_value | 90.1% | 93.9% | 87.8% | 3,013.0 | 46.4 | 67.6% |
| Supply 95%, trucks 130% | topsis_line | 89.6% | 93.2% | 87.0% | 2,984.8 | 58.2 | 71.4% |
| Supply 95%, trucks 130% | pro_rata | 90.1% | 93.8% | 88.4% | 3,002.3 | 55.9 | 72.0% |
| Supply 95%, trucks 130% | fifo | 89.0% | 92.5% | 80.4% | 2,963.0 | 57.7 | 71.9% |
| Supply 95%, trucks 105% | topsis | 90.2% | 93.9% | 87.8% | 3,007.4 | 56.0 | 87.6% |
| Supply 95%, trucks 105% | topsis_entropy | 90.4% | 94.1% | 88.2% | 3,012.5 | 56.6 | 87.6% |
| Supply 95%, trucks 105% | marginal_value | 89.7% | 93.6% | 87.5% | 3,003.4 | 45.4 | 83.0% |
| Supply 95%, trucks 105% | topsis_line | 88.7% | 92.1% | 85.3% | 2,952.2 | 57.9 | 87.7% |
| Supply 95%, trucks 105% | pro_rata | 88.8% | 92.4% | 86.8% | 2,958.1 | 54.1 | 87.4% |
| Supply 95%, trucks 105% | fifo | 88.5% | 92.0% | 81.1% | 2,947.0 | 57.3 | 88.2% |
| Supply 85%, trucks 130% | topsis | 84.7% | 88.1% | 81.5% | 2,831.0 | 45.0 | 63.7% |
| Supply 85%, trucks 130% | topsis_entropy | 84.6% | 88.1% | 81.6% | 2,828.9 | 45.6 | 63.3% |
| Supply 85%, trucks 130% | marginal_value | 84.5% | 88.0% | 81.7% | 2,828.9 | 41.5 | 62.5% |
| Supply 85%, trucks 130% | topsis_line | 83.9% | 87.4% | 79.1% | 2,801.7 | 47.7 | 64.0% |
| Supply 85%, trucks 130% | pro_rata | 84.1% | 87.7% | 82.0% | 2,811.0 | 44.9 | 64.5% |
| Supply 85%, trucks 130% | fifo | 83.5% | 86.9% | 72.0% | 2,788.6 | 48.0 | 64.8% |
| Supply 85%, trucks 105% | topsis | 84.6% | 88.1% | 81.5% | 2,829.0 | 45.1 | 78.7% |
| Supply 85%, trucks 105% | topsis_entropy | 84.6% | 88.1% | 81.6% | 2,828.2 | 45.7 | 78.5% |
| Supply 85%, trucks 105% | marginal_value | 84.4% | 88.0% | 81.6% | 2,827.0 | 41.3 | 77.2% |
| Supply 85%, trucks 105% | topsis_line | 83.7% | 87.2% | 79.1% | 2,796.4 | 47.8 | 79.2% |
| Supply 85%, trucks 105% | pro_rata | 83.8% | 87.4% | 81.5% | 2,800.0 | 44.7 | 79.5% |
| Supply 85%, trucks 105% | fifo | 83.4% | 86.8% | 72.2% | 2,785.4 | 47.9 | 80.0% |

### Net margin difference vs. pro-rata ($)

| policy | Supply 85%, trucks 105% | Supply 85%, trucks 130% | Supply 95%, trucks 105% | Supply 95%, trucks 130% |
|---|---|---|---|---|
| topsis | +28,936 | +20,012 | +49,289 | +15,091 |
| topsis_entropy | +28,187 | +17,896 | +54,410 | +12,611 |
| marginal_value | +27,018 | +17,830 | +45,241 | +10,649 |
| topsis_line | -3,601 | -9,291 | -5,914 | -17,476 |
| pro_rata | +0 | +0 | +0 | +0 |
| fifo | -14,620 | -22,407 | -11,096 | -39,373 |

## 5. TOPSIS weight sensitivity

500 draws, each weight multiplied by U(0.8, 1.2), on 82,469 unit increments of one shortage day.

* Spearman rank correlation with the baseline: mean 0.993, 5th percentile 0.979.
* Overlap of the top 17,153 increments (those that get stock): mean 97.4%, 5th percentile 95.3%.

Spearman correlation between the criteria:

| criterion | stockout_risk | days_of_cover | margin_at_risk | spoilage_risk | abc_importance |
|---|---|---|---|---|---|
| stockout_risk | 1.000 | -0.770 | 0.900 | -0.030 | -0.400 |
| days_of_cover | -0.770 | 1.000 | -0.670 | 0.030 | 0.020 |
| margin_at_risk | 0.900 | -0.670 | 1.000 | 0.030 | -0.210 |
| spoilage_risk | -0.030 | 0.030 | 0.030 | 1.000 | 0.090 |
| abc_importance | -0.400 | 0.020 | -0.210 | 0.090 | 1.000 |
