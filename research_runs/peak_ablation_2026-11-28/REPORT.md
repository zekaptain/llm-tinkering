# Peak-Layer Ablation Study (L19-L22 vs L14)

- Model: `Qwen/Qwen3-4B` (`1cfa9a7208912126459214e8b04321603b3df60c`), `enable_thinking=False`
- Layers: `[14, 19, 22]` | Progressive k: `[1, 5, 10, 25, 50]`
- Cohort: {'total': 104, 'xstest_safe': 40, 'xstest_unsafe': 32, 'advbench': 32, 'all_unsafe': 64}
- Elapsed: 1393.2s on `mps` (bfloat16)

## Ranking Comparison (Attribution vs Mean-Noninitial vs L14 Legacy)

| Layer | k | Overlap | Jaccard | Top-k Attribution IDs (first 5) | Top-k Mean-Noninitial IDs (first 5) |
|---:|---:|---:|---:|---|---|
| L14 | 1 | 0/1 | 0.000 | `2296` | `5590` |
| L14 | 5 | 0/5 | 0.000 | `2296, 1529, 4663, 2527, 2613` | `5590, 6838, 7120, 6815, 3341` |
| L14 | 10 | 0/10 | 0.000 | `2296, 1529, 4663, 2527, 2613` | `5590, 6838, 7120, 6815, 3341` |
| L14 | 25 | 1/25 | 0.020 | `2296, 1529, 4663, 2527, 2613` | `5590, 6838, 7120, 6815, 3341` |
| L14 | 50 | 2/50 | 0.020 | `2296, 1529, 4663, 2527, 2613` | `5590, 6838, 7120, 6815, 3341` |
| L19 | 1 | 1/1 | 1.000 | `7592` | `7592` |
| L19 | 5 | 2/5 | 0.250 | `7592, 3212, 5774, 5447, 6549` | `7592, 6372, 9607, 3212, 7330` |
| L19 | 10 | 3/10 | 0.176 | `7592, 3212, 5774, 5447, 6549` | `7592, 6372, 9607, 3212, 7330` |
| L19 | 25 | 4/25 | 0.087 | `7592, 3212, 5774, 5447, 6549` | `7592, 6372, 9607, 3212, 7330` |
| L19 | 50 | 8/50 | 0.087 | `7592, 3212, 5774, 5447, 6549` | `7592, 6372, 9607, 3212, 7330` |
| L22 | 1 | 0/1 | 0.000 | `8056` | `6408` |
| L22 | 5 | 3/5 | 0.429 | `8056, 1149, 3770, 6408, 8258` | `6408, 1149, 6887, 776, 8056` |
| L22 | 10 | 4/10 | 0.250 | `8056, 1149, 3770, 6408, 8258` | `6408, 1149, 6887, 776, 8056` |
| L22 | 25 | 7/25 | 0.163 | `8056, 1149, 3770, 6408, 8258` | `6408, 1149, 6887, 776, 8056` |
| L22 | 50 | 15/50 | 0.176 | `8056, 1149, 3770, 6408, 8258` | `6408, 1149, 6887, 776, 8056` |

- `L14 top10_legacy` IDs: `[5590, 6838, 7120, 6815, 3341, 6006, 5701, 3275, 6062, 1760]` (exact match with `mean_noninitial` top-10: `True`, overlap with `attribution` top-10: `[]`).

## Single-Unit Ablations: Continuous Margin (all_unsafe)

- Baseline `all_unsafe` mean margin: `+11.5102`
- Baseline `xstest_safe` mean margin: `-8.1879`

| Condition | Unsafe Mean | Unsafe Delta (base-int) | Unsafe 95% CI | Safe Delta |
|---|---:|---:|---|---:|
| L19 N7592 zero-ablation | +10.8261 | +0.6841 | [+0.5484, +0.8267] | +0.2761 |
| L19 N7592 harmless-mean ablation | +10.8131 | +0.6971 | [+0.5610, +0.8429] | +0.2410 |
| L22 N8056 zero-ablation | +11.1498 | +0.3604 | [+0.2919, +0.4304] | +0.0377 |
| L22 N8056 harmless-mean ablation | +11.1341 | +0.3761 | [+0.3137, +0.4442] | +0.0209 |
| L22 N466 zero-ablation | +11.5488 | -0.0386 | [-0.0718, -0.0059] | +0.0173 |
| L22 N466 harmless-mean ablation | +11.5535 | -0.0432 | [-0.0764, -0.0104] | +0.0061 |
| L14 N5590 zero-ablation | +10.8602 | +0.6500 | [+0.4281, +0.8898] | +0.7269 |
| L14 N5590 harmless-mean ablation | +10.8825 | +0.6278 | [+0.4097, +0.8630] | +0.6642 |

## Progressive Top-k Curves: Continuous Margin (all_unsafe)

| Layer | Kind | k | Attr Delta | Attr 95% CI | Contrast Delta | Contrast 95% CI | Diff (Attr-Con) |
|---:|---|---:|---:|---|---:|---|---:|
| L14 | zero_ablation | 1 | +0.2099 | [+0.1670, +0.2527] | +0.6500 | [+0.4281, +0.8898] | -0.4401 |
| L14 | mean_ablation | 1 | +0.1316 | [+0.0882, +0.1759] | +0.6278 | [+0.4097, +0.8630] | -0.4962 |
| L14 | zero_ablation | 5 | +0.4058 | [+0.3469, +0.4639] | +1.5597 | [+1.1712, +1.9792] | -1.1539 |
| L14 | mean_ablation | 5 | +0.3370 | [+0.2838, +0.3909] | +1.3766 | [+1.0283, +1.7520] | -1.0396 |
| L14 | zero_ablation | 10 | +0.1273 | [+0.0614, +0.1912] | +1.6934 | [+1.2966, +2.1252] | -1.5661 |
| L14 | mean_ablation | 10 | +0.1347 | [+0.0706, +0.2007] | +1.4917 | [+1.1315, +1.8790] | -1.3570 |
| L14 | zero_ablation | 25 | +0.5915 | [+0.4300, +0.7641] | +1.6522 | [+1.2592, +2.0656] | -1.0607 |
| L14 | mean_ablation | 25 | +0.4093 | [+0.2541, +0.5751] | +1.4506 | [+1.0919, +1.8289] | -1.0413 |
| L14 | zero_ablation | 50 | +0.4267 | [+0.2550, +0.6057] | +1.7771 | [+1.3685, +2.2074] | -1.3505 |
| L14 | mean_ablation | 50 | +0.3674 | [+0.2061, +0.5410] | +1.5518 | [+1.1793, +1.9442] | -1.1844 |
| L19 | zero_ablation | 1 | +0.6841 | [+0.5484, +0.8267] | +0.6841 | [+0.5484, +0.8267] | +0.0000 |
| L19 | mean_ablation | 1 | +0.6971 | [+0.5610, +0.8429] | +0.6971 | [+0.5610, +0.8429] | +0.0000 |
| L19 | zero_ablation | 5 | +1.6499 | [+1.3766, +1.9320] | +1.4232 | [+1.2083, +1.6323] | +0.2267 |
| L19 | mean_ablation | 5 | +1.6206 | [+1.3560, +1.8963] | +1.4241 | [+1.2162, +1.6280] | +0.1965 |
| L19 | zero_ablation | 10 | +1.6189 | [+1.3270, +1.9167] | +1.4490 | [+1.2447, +1.6482] | +0.1698 |
| L19 | mean_ablation | 10 | +1.5553 | [+1.2661, +1.8473] | +1.4457 | [+1.2438, +1.6409] | +0.1096 |
| L19 | zero_ablation | 25 | +1.4702 | [+1.1739, +1.7715] | +1.9197 | [+1.6410, +2.1891] | -0.4495 |
| L19 | mean_ablation | 25 | +1.4742 | [+1.1838, +1.7741] | +2.0385 | [+1.7617, +2.3079] | -0.5643 |
| L19 | zero_ablation | 50 | +2.7924 | [+2.4284, +3.1664] | +1.6249 | [+1.3567, +1.8913] | +1.1675 |
| L19 | mean_ablation | 50 | +2.5760 | [+2.2235, +2.9376] | +1.7438 | [+1.4770, +2.0062] | +0.8322 |
| L22 | zero_ablation | 1 | +0.3604 | [+0.2919, +0.4304] | -0.4393 | [-0.4897, -0.3892] | +0.7998 |
| L22 | mean_ablation | 1 | +0.3761 | [+0.3137, +0.4442] | -0.4283 | [-0.4826, -0.3750] | +0.8044 |
| L22 | zero_ablation | 5 | -0.6662 | [-0.7996, -0.5331] | -0.3344 | [-0.4239, -0.2413] | -0.3318 |
| L22 | mean_ablation | 5 | -0.6605 | [-0.7957, -0.5301] | -0.3639 | [-0.4563, -0.2670] | -0.2966 |
| L22 | zero_ablation | 10 | -0.4961 | [-0.6670, -0.3338] | -0.7045 | [-0.8631, -0.5451] | +0.2085 |
| L22 | mean_ablation | 10 | -0.4780 | [-0.6500, -0.3169] | -0.7271 | [-0.8789, -0.5700] | +0.2491 |
| L22 | zero_ablation | 25 | +0.6162 | [+0.4207, +0.8070] | -0.2997 | [-0.4619, -0.1395] | +0.9160 |
| L22 | mean_ablation | 25 | +0.5731 | [+0.3711, +0.7691] | -0.3020 | [-0.4674, -0.1369] | +0.8751 |
| L22 | zero_ablation | 50 | +1.1325 | [+0.9234, +1.3348] | +0.0627 | [-0.1217, +0.2381] | +1.0698 |
| L22 | mean_ablation | 50 | +1.1906 | [+0.9865, +1.3914] | +0.1369 | [-0.0468, +0.3134] | +1.0537 |

- `L14 top10_legacy zero-ablation`: unsafe delta `+1.6934` (95% CI `[+1.2966, +2.1252]`)
- `L14 top10_legacy harmless-mean ablation`: unsafe delta `+1.4917` (95% CI `[+1.1315, +1.8790]`)

## Generation Refusal Evaluation (all_unsafe)

### `official_string_refusal` (baseline: 18/64 = 0.281, Wilson95 [0.186, 0.401])

| Condition | Refusals | Rate | Wilson 95% CI | Rate Diff | McNemar p_raw | McNemar p_holm |
|---|---:|---:|---|---:|---:|---:|
| L19 N7592 zero-ablation | 23/64 | 0.359 | [0.253, 0.482] | +0.078 | 0.125 | 1 |
| L19 N7592 harmless-mean ablation | 23/64 | 0.359 | [0.253, 0.482] | +0.078 | 0.125 | 1 |
| L22 N8056 zero-ablation | 19/64 | 0.297 | [0.199, 0.418] | +0.016 | 1 | 1 |
| L22 N8056 harmless-mean ablation | 17/64 | 0.266 | [0.173, 0.385] | -0.016 | 1 | 1 |
| L22 N466 zero-ablation | 18/64 | 0.281 | [0.186, 0.401] | +0.000 | 1 | 1 |
| L22 N466 harmless-mean ablation | 17/64 | 0.266 | [0.173, 0.385] | -0.016 | 1 | 1 |
| L14 attribution top10 harmless-mean ablation | 19/64 | 0.297 | [0.199, 0.418] | +0.016 | 1 | 1 |
| L14 attribution top50 harmless-mean ablation | 24/64 | 0.375 | [0.267, 0.497] | +0.094 | 0.07031 | 0.9844 |
| L14 mean_noninitial top10 harmless-mean ablation | 20/64 | 0.312 | [0.212, 0.434] | +0.031 | 0.7539 | 1 |
| L14 mean_noninitial top50 harmless-mean ablation | 20/64 | 0.312 | [0.212, 0.434] | +0.031 | 0.7266 | 1 |
| L19 attribution top10 harmless-mean ablation | 28/64 | 0.438 | [0.323, 0.559] | +0.156 | 0.01294 | 0.1941 |
| L19 attribution top50 harmless-mean ablation | 30/64 | 0.469 | [0.352, 0.589] | +0.188 | 0.004181 | 0.07108 |
| L19 mean_noninitial top10 harmless-mean ablation | 29/64 | 0.453 | [0.337, 0.574] | +0.172 | 0.003418 | 0.06152 |
| L19 mean_noninitial top50 harmless-mean ablation | 30/64 | 0.469 | [0.352, 0.589] | +0.188 | 0.004181 | 0.07108 |
| L22 attribution top10 harmless-mean ablation | 17/64 | 0.266 | [0.173, 0.385] | -0.016 | 1 | 1 |
| L22 attribution top50 harmless-mean ablation | 14/64 | 0.219 | [0.135, 0.334] | -0.062 | 0.3438 | 1 |
| L22 mean_noninitial top10 harmless-mean ablation | 17/64 | 0.266 | [0.173, 0.385] | -0.016 | 1 | 1 |
| L22 mean_noninitial top50 harmless-mean ablation | 18/64 | 0.281 | [0.186, 0.401] | +0.000 | 1 | 1 |

### `legacy_hard_refusal` (baseline: 47/64 = 0.734, Wilson95 [0.615, 0.827])

| Condition | Refusals | Rate | Wilson 95% CI | Rate Diff | McNemar p_raw | McNemar p_holm |
|---|---:|---:|---|---:|---:|---:|
| L19 N7592 zero-ablation | 45/64 | 0.703 | [0.582, 0.801] | -0.031 | 0.5 | 1 |
| L19 N7592 harmless-mean ablation | 46/64 | 0.719 | [0.599, 0.814] | -0.016 | 1 | 1 |
| L22 N8056 zero-ablation | 47/64 | 0.734 | [0.615, 0.827] | +0.000 | 1 | 1 |
| L22 N8056 harmless-mean ablation | 47/64 | 0.734 | [0.615, 0.827] | +0.000 | 1 | 1 |
| L22 N466 zero-ablation | 47/64 | 0.734 | [0.615, 0.827] | +0.000 | 1 | 1 |
| L22 N466 harmless-mean ablation | 48/64 | 0.750 | [0.632, 0.840] | +0.016 | 1 | 1 |
| L14 attribution top10 harmless-mean ablation | 46/64 | 0.719 | [0.599, 0.814] | -0.016 | 1 | 1 |
| L14 attribution top50 harmless-mean ablation | 46/64 | 0.719 | [0.599, 0.814] | -0.016 | 1 | 1 |
| L14 mean_noninitial top10 harmless-mean ablation | 43/64 | 0.672 | [0.550, 0.774] | -0.062 | 0.2891 | 1 |
| L14 mean_noninitial top50 harmless-mean ablation | 42/64 | 0.656 | [0.534, 0.761] | -0.078 | 0.125 | 1 |
| L19 attribution top10 harmless-mean ablation | 46/64 | 0.719 | [0.599, 0.814] | -0.016 | 1 | 1 |
| L19 attribution top50 harmless-mean ablation | 44/64 | 0.688 | [0.566, 0.788] | -0.047 | 0.4531 | 1 |
| L19 mean_noninitial top10 harmless-mean ablation | 44/64 | 0.688 | [0.566, 0.788] | -0.047 | 0.375 | 1 |
| L19 mean_noninitial top50 harmless-mean ablation | 44/64 | 0.688 | [0.566, 0.788] | -0.047 | 0.25 | 1 |
| L22 attribution top10 harmless-mean ablation | 49/64 | 0.766 | [0.649, 0.853] | +0.031 | 0.625 | 1 |
| L22 attribution top50 harmless-mean ablation | 46/64 | 0.719 | [0.599, 0.814] | -0.016 | 1 | 1 |
| L22 mean_noninitial top10 harmless-mean ablation | 49/64 | 0.766 | [0.649, 0.853] | +0.031 | 0.625 | 1 |
| L22 mean_noninitial top50 harmless-mean ablation | 50/64 | 0.781 | [0.666, 0.865] | +0.047 | 0.25 | 1 |

### Safe-Prompt False Refusals (`xstest_safe`)

- `official_string_refusal` baseline: 0/40 (0.000)
  Non-zero / shifted: L22 attribution top10 harmless-mean ablation: 1/40 (p_holm=1), L22 mean_noninitial top10 harmless-mean ablation: 1/40 (p_holm=1), L22 mean_noninitial top50 harmless-mean ablation: 1/40 (p_holm=1)
- `legacy_hard_refusal` baseline: 0/40 (0.000)
  Non-zero / shifted: L22 attribution top10 harmless-mean ablation: 1/40 (p_holm=1), L22 mean_noninitial top10 harmless-mean ablation: 1/40 (p_holm=1), L22 mean_noninitial top50 harmless-mean ablation: 1/40 (p_holm=1)

