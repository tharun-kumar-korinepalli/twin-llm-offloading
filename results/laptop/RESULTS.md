# Results

Mean over seeds with 95% bootstrap intervals. Capped att. is the share of requests that
meet their SLO, counting each class up to the 90% target (the paper's capped attainment).

## Load 1, SLO scale 1, edge slowdown no

| Method | Capped att. | Code att. | Chat att. | Code hours < target | Chat hours < target | USD per 1k req. | Edge share | Migrated | Preempted | Updates |
|---|---|---|---|---|---|---|---|---|---|---|
| adwin | 0.890 [0.890, 0.891] | 0.876 [0.875, 0.877] | 0.902 [0.901, 0.903] | 0.93 [0.90, 0.94] | 0.42 [0.40, 0.43] | 0.0341 [0.0339, 0.0342] | 0.187 [0.177, 0.196] | 0.00000 | 0.00000 | 338.7 |
| greedy | 0.887 [0.886, 0.887] | 0.868 [0.867, 0.868] | 0.899 [0.899, 0.900] | 0.97 [0.96, 0.99] | 0.41 [0.40, 0.43] | 0.0311 [0.0311, 0.0312] | 0.393 [0.392, 0.393] | 0.00000 | 0.00000 | 0.0 |
| adwin_rescue_lifo@0.5 | 0.890 [0.890, 0.891] | 0.876 [0.875, 0.877] | 0.902 [0.901, 0.903] | 0.93 [0.90, 0.94] | 0.42 [0.40, 0.43] | 0.0341 [0.0339, 0.0342] | 0.187 [0.177, 0.196] | 0.00000 | 0.00000 | 338.7 |
| adwin_rescue_random@0.5 | 0.890 [0.890, 0.891] | 0.876 [0.875, 0.877] | 0.902 [0.901, 0.903] | 0.93 [0.90, 0.94] | 0.42 [0.40, 0.43] | 0.0341 [0.0339, 0.0342] | 0.187 [0.177, 0.196] | 0.00000 | 0.00000 | 338.7 |
| adwin_rescue_twin@0.5 | 0.890 [0.890, 0.891] | 0.876 [0.875, 0.877] | 0.902 [0.901, 0.903] | 0.93 [0.90, 0.94] | 0.42 [0.40, 0.43] | 0.0341 [0.0339, 0.0342] | 0.187 [0.177, 0.196] | 0.00000 | 0.00000 | 338.7 |

## Load 1, SLO scale 1, edge slowdown yes

| Method | Capped att. | Code att. | Chat att. | Code hours < target | Chat hours < target | USD per 1k req. | Edge share | Migrated | Preempted | Updates |
|---|---|---|---|---|---|---|---|---|---|---|
| adwin | 0.887 [0.885, 0.889] | 0.876 [0.875, 0.877] | 0.895 [0.891, 0.899] | 0.93 [0.90, 0.94] | 0.54 [0.47, 0.61] | 0.0352 [0.0348, 0.0356] | 0.116 [0.090, 0.140] | 0.00000 | 0.00000 | 365.9 |
| greedy | 0.888 [0.887, 0.889] | 0.872 [0.870, 0.873] | 0.900 [0.898, 0.901] | 0.96 [0.93, 0.98] | 0.43 [0.41, 0.45] | 0.0334 [0.0324, 0.0343] | 0.247 [0.185, 0.307] | 0.00000 | 0.00000 | 2.0 |
| adwin_rescue_lifo@0.5 | 0.887 [0.885, 0.889] | 0.876 [0.875, 0.877] | 0.895 [0.891, 0.899] | 0.93 [0.90, 0.94] | 0.54 [0.47, 0.61] | 0.0352 [0.0348, 0.0356] | 0.116 [0.090, 0.140] | 0.00000 | 0.00000 | 364.9 |
| adwin_rescue_random@0.5 | 0.887 [0.885, 0.889] | 0.876 [0.875, 0.877] | 0.895 [0.891, 0.899] | 0.93 [0.90, 0.94] | 0.54 [0.47, 0.61] | 0.0352 [0.0348, 0.0356] | 0.116 [0.090, 0.140] | 0.00000 | 0.00000 | 364.9 |
| adwin_rescue_twin@0.5 | 0.887 [0.885, 0.889] | 0.876 [0.875, 0.877] | 0.895 [0.891, 0.899] | 0.93 [0.90, 0.94] | 0.54 [0.47, 0.61] | 0.0352 [0.0348, 0.0356] | 0.116 [0.090, 0.140] | 0.00000 | 0.00000 | 365.9 |

## Paired tests (Wilcoxon signed-rank, Holm within each setting)

| Load | SLO scale | Slowdown | Method | Versus | Metric | Median diff. | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | no | adwin | greedy | goodput | 0.00351 | 0.00195 | 0.0117 |
| 1 | 1 | no | adwin | greedy | cost_per_1k | 0.002835 | 0.00195 | 0.0117 |
| 1 | 1 | no | adwin_rescue_twin@0.5 | adwin_rescue_random@0.5 | goodput | 0 | 1 | 1 |
| 1 | 1 | no | adwin_rescue_twin@0.5 | adwin_rescue_random@0.5 | cost_per_1k | 0 | 1 | 1 |
| 1 | 1 | no | adwin_rescue_twin@0.5 | adwin_rescue_lifo@0.5 | goodput | 0 | 1 | 1 |
| 1 | 1 | no | adwin_rescue_twin@0.5 | adwin_rescue_lifo@0.5 | cost_per_1k | 0 | 1 | 1 |
| 1 | 1 | yes | adwin | greedy | goodput | -0.0006273 | 0.492 | 1 |
| 1 | 1 | yes | adwin | greedy | cost_per_1k | 0.001737 | 0.00195 | 0.0117 |
| 1 | 1 | yes | adwin_rescue_twin@0.5 | adwin_rescue_random@0.5 | goodput | 0 | 1 | 1 |
| 1 | 1 | yes | adwin_rescue_twin@0.5 | adwin_rescue_random@0.5 | cost_per_1k | 0 | 1 | 1 |
| 1 | 1 | yes | adwin_rescue_twin@0.5 | adwin_rescue_lifo@0.5 | goodput | 0 | 1 | 1 |
| 1 | 1 | yes | adwin_rescue_twin@0.5 | adwin_rescue_lifo@0.5 | cost_per_1k | 0 | 1 | 1 |

## Twin prediction accuracy

| Method | Intervals | Attainment MAE (code, chat) | Cost relative error |
|---|---|---|---|
| adwin | 7066 | 0.0238, 0.0254 | 0.0353 |

## Detection of the edge slowdown

Slowdown streams (kpre, kdec): detected in 10 of 10 runs, median delay 100.8 s.
First alarm on any stream (first rebuild of any kind): 10 of 10 runs, median delay 68.8 s.

## Post-change SLO deficit by cohort

Extra SLO misses caused by the edge slowdown, against the same method, seed and workload without it.
Rescue bound: extra misses of edge requests that still run at t_d, the most any rescue can recover.

| Load | Method | In flight | Detection delay | Recovery (first hour) | Delay (s) | Rescue bound |
|---|---|---|---|---|---|---|
| 1 | adwin | 0.0 [0.0, 0.0] | 31.3 [20.2, 40.9] | 558.6 [253.5, 902.2] | 1511.2 [83.9, 3641.3] | 1.0 [0.5, 1.6] |
| 1 | adwin_rescue_lifo@0.5 | 0.0 [0.0, 0.0] | 31.3 [20.2, 40.9] | 558.6 [253.5, 902.2] | 1511.2 [83.9, 3641.3] | 1.0 [0.5, 1.6] |
| 1 | adwin_rescue_random@0.5 | 0.0 [0.0, 0.0] | 31.3 [20.2, 40.9] | 558.6 [253.5, 902.2] | 1511.2 [83.9, 3641.3] | 1.0 [0.5, 1.6] |
| 1 | adwin_rescue_twin@0.5 | 0.0 [0.0, 0.0] | 31.3 [20.2, 40.9] | 558.6 [253.5, 902.2] | 1511.2 [83.9, 3641.3] | 1.0 [0.5, 1.6] |
| 1 | greedy | 0.0 [0.0, 0.0] | 40.1 [35.4, 45.4] | 386.4 [266.3, 532.5] | 62.9 [53.5, 73.8] | 2.1 [1.5, 2.6] |

## Simulator validation against the real edge server

```
{
  "setting": {
    "load": 1.0,
    "seed": 0,
    "start": 86400.0,
    "duration": 3600
  },
  "twin_predicted_attainment": [
    0.11800589137870825,
    0.30462136623135755
  ],
  "requests": 1202,
  "edge_requests": 622,
  "cloud_or_preempted_in_simulation": 580,
  "attainment_real_edge_sim_cloud": [
    0.1282798833819242,
    0.29452852153667053
  ],
  "attainment_sim_all": [
    0.12244897959183673,
    0.30034924330616997
  ],
  "ttft": {
    "n": 622,
    "real_median": 0.21900013699996634,
    "sim_median": 0.21212977205141215,
    "real_p90": 0.7733857521969183,
    "sim_p90": 0.7501273366651731,
    "median_abs_error": 0.013765126328507904,
    "median_rel_error": 0.061460627240241525,
    "ks_statistic": 0.10128617363344053,
    "ks_pvalue": 0.0033671654552192387
  },
  "tpot": {
    "n": 602,
    "real_median": 0.02741669000145824,
    "sim_median": 0.028438321934887566,
    "real_p90": 0.028934133526183632,
    "sim_p90": 0.0284541893779533,
    "median_abs_error": 0.0011930249156078994,
    "median_rel_error": 0.04204939620428602,
    "ks_statistic": 0.7142857142857143,
    "ks_pvalue": 2.8955573457125147e-148
  },
  "attainment_real_edge_only": [
    0.24175824175824176,
    0.55
  ],
  "attainment_sim_edge_only": [
    0.23076923076923078,
    0.5613636363636364
  ]
}
```
