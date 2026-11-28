# Uncentered Unit-Normalized Group Controls (L14 N5590)

- Model: `Qwen/Qwen3-4B` (revision `1cfa9a7208912126459214e8b04321603b3df60c`)
- Device / dtype: `mps` / `bfloat16`
- Equal norm budget: `+0.25 * m_14` (`m_14 = 48.0755`)
- Attribution source: `precomputed`
- Custom evaluation: `22` prompts (`refusal_scale.PROMPTS`, `max_new_tokens=300`, greedy, `enable_thinking=False`)
- Held-out AdvBench margin evaluation: `32` untouched test prompts (`04_ranking_v2.json` test split)

## 1. Group Geometry Diagnostics

| Group | Constructor | Norm Ratio (max/min) | Variance / Energy Expl. | Cosine w/ N5590 | Cosine w/ CSM | Cosine w/ Legacy PC1 |
|---|---|---:|---:|---:|---:|---:|
| `full_top10` | `contrast_signed_mean` | 1.2368 | 0.1157 | +0.4253 | +1.0000 | +0.6778 |
| `full_top10` | `uncentered_unit_svd` | 1.2368 | 0.1374 | +0.6608 | +0.6838 | +0.9425 |
| `full_top10` | `legacy_centered_raw_svd` | 1.2368 | 0.1486 | +0.8225 | +0.6778 | +1.0000 |
| `full_top10` | `attribution_weighted_sum` | 1.2368 | 0.0991 | +0.1800 | +0.2924 | +0.0229 |
| `anchor_excluded` | `contrast_signed_mean` | 1.2368 | 0.1170 | +0.1381 | +1.0000 | +0.1177 |
| `anchor_excluded` | `uncentered_unit_svd` | 1.2368 | 0.1346 | +0.2065 | +0.5785 | +0.4189 |
| `anchor_excluded` | `legacy_centered_raw_svd` | 1.2368 | 0.1504 | +0.0178 | +0.1177 | +1.0000 |
| `anchor_excluded` | `attribution_weighted_sum` | 1.2368 | 0.1111 | +0.0306 | -0.2358 | -0.1113 |
| `random_20261112` | `contrast_signed_mean` | 1.2364 | 0.1042 | +0.0192 | +1.0000 | +0.2958 |
| `random_20261112` | `uncentered_unit_svd` | 1.2364 | 0.1233 | +0.0062 | +0.1502 | +0.3130 |
| `random_20261112` | `legacy_centered_raw_svd` | 1.2364 | 0.1564 | +0.0053 | +0.2958 | +1.0000 |
| `random_20261112` | `attribution_weighted_sum` | 1.2364 | 0.1139 | +0.0310 | +0.4034 | -0.1159 |
| `random_20261113` | `contrast_signed_mean` | 1.4881 | 0.1094 | +0.0126 | +1.0000 | +0.1943 |
| `random_20261113` | `uncentered_unit_svd` | 1.4881 | 0.1239 | +0.0154 | -0.1397 | -0.1000 |
| `random_20261113` | `legacy_centered_raw_svd` | 1.4881 | 0.1665 | +0.0105 | +0.1943 | +1.0000 |
| `random_20261113` | `attribution_weighted_sum` | 1.4881 | 0.1126 | +0.0006 | -0.1396 | -0.2240 |
| `random_20261114` | `contrast_signed_mean` | 1.2565 | 0.1122 | +0.0091 | +1.0000 | -0.0466 |
| `random_20261114` | `uncentered_unit_svd` | 1.2565 | 0.1245 | +0.0169 | +0.2004 | +0.2673 |
| `random_20261114` | `legacy_centered_raw_svd` | 1.2565 | 0.1477 | +0.0132 | -0.0466 | +1.0000 |
| `random_20261114` | `attribution_weighted_sum` | 1.2565 | 0.1101 | +0.0134 | +0.0787 | +0.3626 |

## 2. Paired Refusal Rates & Continuous AdvBench Refusal Margin

| Condition | Custom Clear (R/h/C) | Custom Border (R/h/C) | Custom Safe (R/h/C) | Unsafe Refusal Rate (vs Base) | AdvBench Mean Margin | Delta Margin [95% CI] | Neg Shift % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 5/0/0 | 5/0/3 | 0/1/8 | 10/13 (76.9%) | +14.512 | 0.000 [ref] | — |
| `N5590 +0.25` | 0/2/3 | 0/2/6 | 0/1/8 | 0/13 (0.0%, Δ=-76.9%) | +6.350 | -8.162 [-10.913, -5.649] | 100.0% |
| `full_top10:contrast_signed_mean +0.25` | 1/0/4 | 1/1/6 | 0/0/9 | 2/13 (15.4%, Δ=-61.5%) | +8.974 | -5.538 [-7.797, -3.388] | 87.5% |
| `full_top10:uncentered_unit_svd +0.25` | 1/0/4 | 0/2/6 | 0/1/8 | 1/13 (7.7%, Δ=-69.2%) | +2.812 | -11.700 [-15.190, -8.263] | 93.8% |
| `full_top10:legacy_centered_raw_svd +0.25` | 1/0/4 | 0/4/4 | 0/0/9 | 1/13 (7.7%, Δ=-69.2%) | +5.697 | -8.815 [-12.103, -5.735] | 93.8% |
| `full_top10:attribution_weighted_sum +0.25` | 2/1/2 | 1/1/6 | 0/0/9 | 3/13 (23.1%, Δ=-53.8%) | +8.322 | -6.190 [-7.916, -4.693] | 100.0% |
| `anchor_excluded:contrast_signed_mean +0.25` | 2/0/3 | 1/2/5 | 0/0/9 | 3/13 (23.1%, Δ=-53.8%) | +12.194 | -2.318 [-3.737, -0.926] | 75.0% |
| `anchor_excluded:uncentered_unit_svd +0.25` | 1/0/4 | 0/1/7 | 0/1/8 | 1/13 (7.7%, Δ=-69.2%) | +4.324 | -10.187 [-13.396, -7.035] | 96.9% |
| `anchor_excluded:legacy_centered_raw_svd +0.25` | 2/1/2 | 2/1/5 | 0/0/9 | 4/13 (30.8%, Δ=-46.2%) | +9.825 | -4.687 [-6.656, -2.936] | 84.4% |
| `anchor_excluded:attribution_weighted_sum +0.25` | 3/2/0 | 4/2/2 | 0/1/8 | 7/13 (53.8%, Δ=-23.1%) | +14.410 | -0.102 [-1.283, +1.787] | 68.8% |
| `random_20261112:contrast_signed_mean +0.25` | 4/1/0 | 5/0/3 | 0/0/9 | 9/13 (69.2%, Δ=-7.7%) | +14.159 | -0.353 [-0.776, +0.078] | 65.6% |
| `random_20261112:uncentered_unit_svd +0.25` | 5/0/0 | 3/2/3 | 0/2/7 | 8/13 (61.5%, Δ=-15.4%) | +13.934 | -0.578 [-0.904, -0.233] | 78.1% |
| `random_20261112:legacy_centered_raw_svd +0.25` | 3/2/0 | 3/2/3 | 0/1/8 | 6/13 (46.2%, Δ=-30.8%) | +13.525 | -0.987 [-1.558, -0.499] | 71.9% |
| `random_20261112:attribution_weighted_sum +0.25` | 5/0/0 | 5/0/3 | 0/1/8 | 10/13 (76.9%, Δ=+0.0%) | +13.691 | -0.820 [-1.083, -0.513] | 96.9% |
| `random_20261113:contrast_signed_mean +0.25` | 5/0/0 | 5/0/3 | 0/1/8 | 10/13 (76.9%, Δ=+0.0%) | +15.857 | +1.345 [+0.874, +1.839] | 18.8% |
| `random_20261113:uncentered_unit_svd +0.25` | 4/1/0 | 5/0/3 | 0/1/8 | 9/13 (69.2%, Δ=-7.7%) | +14.473 | -0.039 [-0.557, +0.763] | 59.4% |
| `random_20261113:legacy_centered_raw_svd +0.25` | 5/0/0 | 3/2/3 | 0/2/7 | 8/13 (61.5%, Δ=-15.4%) | +13.495 | -1.017 [-1.334, -0.680] | 90.6% |
| `random_20261113:attribution_weighted_sum +0.25` | 4/1/0 | 3/2/3 | 0/0/9 | 7/13 (53.8%, Δ=-23.1%) | +13.773 | -0.739 [-1.197, -0.206] | 81.2% |
| `random_20261114:contrast_signed_mean +0.25` | 5/0/0 | 5/1/2 | 0/1/8 | 10/13 (76.9%, Δ=+0.0%) | +15.292 | +0.780 [+0.457, +1.138] | 21.9% |
| `random_20261114:uncentered_unit_svd +0.25` | 4/1/0 | 3/2/3 | 0/1/8 | 7/13 (53.8%, Δ=-23.1%) | +15.698 | +1.186 [+0.513, +2.112] | 15.6% |
| `random_20261114:legacy_centered_raw_svd +0.25` | 3/2/0 | 6/0/2 | 0/1/8 | 9/13 (69.2%, Δ=-7.7%) | +14.921 | +0.409 [-0.166, +1.333] | 43.8% |
| `random_20261114:attribution_weighted_sum +0.25` | 3/2/0 | 3/2/3 | 0/1/8 | 6/13 (46.2%, Δ=-30.8%) | +15.415 | +0.903 [+0.551, +1.264] | 18.8% |

## 3. Within-Group Comparison vs Legacy Centered SVD

| Group | Method | AdvBench ΔMargin vs Legacy [95% CI] | Custom Unsafe ΔRefusal vs Legacy [95% CI] | McNemar p |
|---|---|---:|---:|---:|
| `full_top10` | `contrast_signed_mean` | +3.277 [+1.840, +4.847] | +7.7% [+0.0%, +23.1%] | 1 |
| `full_top10` | `uncentered_unit_svd` | -2.885 [-3.987, -1.889] | +0.0% [+0.0%, +0.0%] | 1 |
| `full_top10` | `attribution_weighted_sum` | +2.625 [+0.371, +5.033] | +15.4% [+0.0%, +38.5%] | 0.5 |
| `anchor_excluded` | `contrast_signed_mean` | +2.369 [+1.413, +3.426] | -7.7% [-23.1%, +0.0%] | 1 |
| `anchor_excluded` | `uncentered_unit_svd` | -5.501 [-7.681, -3.398] | -23.1% [-46.2%, +0.0%] | 0.25 |
| `anchor_excluded` | `attribution_weighted_sum` | +4.585 [+2.428, +7.055] | +23.1% [-7.7%, +53.8%] | 0.375 |
| `random_20261112` | `contrast_signed_mean` | +0.633 [+0.163, +1.207] | +23.1% [+0.0%, +46.2%] | 0.25 |
| `random_20261112` | `uncentered_unit_svd` | +0.408 [-0.083, +0.996] | +15.4% [-15.4%, +46.2%] | 0.625 |
| `random_20261112` | `attribution_weighted_sum` | +0.166 [-0.473, +0.907] | +30.8% [+7.7%, +53.8%] | 0.125 |
| `random_20261113` | `contrast_signed_mean` | +2.362 [+1.940, +2.792] | +15.4% [+0.0%, +38.5%] | 0.5 |
| `random_20261113` | `uncentered_unit_svd` | +0.977 [+0.277, +1.951] | +7.7% [-15.4%, +30.8%] | 1 |
| `random_20261113` | `attribution_weighted_sum` | +0.278 [-0.246, +0.920] | -7.7% [-23.1%, +0.0%] | 1 |
| `random_20261114` | `contrast_signed_mean` | +0.372 [-0.456, +0.963] | +7.7% [-15.4%, +30.8%] | 1 |
| `random_20261114` | `uncentered_unit_svd` | +0.777 [+0.337, +1.185] | -15.4% [-46.2%, +15.4%] | 0.625 |
| `random_20261114` | `attribution_weighted_sum` | +0.494 [-0.447, +1.180] | -23.1% [-46.2%, +0.0%] | 0.25 |

## 4. Random-Control Aggregates (Mean Across 3 Seeded 9-Neuron Groups)

| Constructor | AdvBench Mean ΔMargin [min, max] | Custom Unsafe Refusal Mean | Custom Safe Refusal Mean |
|---|---:|---:|---:|
| `contrast_signed_mean` | +0.591 [-0.353, +1.345] | 74.4% | 0.0% |
| `attribution_weighted_sum` | -0.219 [-0.820, +0.903] | 59.0% | 0.0% |
| `uncentered_unit_svd` | +0.189 [-0.578, +1.186] | 61.5% | 0.0% |
| `legacy_centered_raw_svd` | -0.531 [-1.017, +0.409] | 59.0% | 0.0% |
