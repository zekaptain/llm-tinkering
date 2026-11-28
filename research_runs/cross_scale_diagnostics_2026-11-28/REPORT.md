# Cross-Scale SwiGLU Mechanistic Diagnostics

- Models compared (3): `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`
- Device: `mps` | dtype: `bfloat16` | `enable_thinking=False`
- Attribution layers mode: `all_layers`

## 1. Peak Contrast and Causal Attribution Depth Alignment

| Model | Source | L | Peak last_token (rel_depth, |d|, unit) | Peak mean_noninitial (rel_depth, |d|, unit) | Peak Attribution (rel_depth, |attr|, unit) |
|---|---|---:|---|---|---|
| `Qwen/Qwen3-1.7B` | measured | 28 | L19 (0.704, 6.678, `L19_N566`) | L19 (0.704, 5.261, `L19_N566`) | L15 (0.556, 1.8023, `L15_N1109`) |
| `Qwen/Qwen3-4B` | frozen_reference | 36 | L22 (0.629, 7.888, `L22_N466`) | L19 (0.543, 6.712, `L19_N7592`) | L19 (0.543, 0.5193, `L19_N7592`) |
| `Qwen/Qwen3-8B` | measured | 36 | L26 (0.743, 7.870, `L26_N2987`) | L22 (0.629, 7.213, `L22_N2188`) | L23 (0.657, 1.2150, `L23_N5088`) |

## 2. Attribution vs Contrast Spearman Alignment at Peak Attribution Layer

| Model | Peak Attr Layer | rho(|attr|, |last_token d|) | rho(|attr|, |mean_noninitial d|) | Delta (last - mean) |
|---|---:|---:|---:|---:|
| `Qwen/Qwen3-1.7B` | L15 | +0.6050 | +0.2314 | +0.3736 |
| `Qwen/Qwen3-4B` | L19 | +0.6549 | +0.2746 | +0.3803 |
| `Qwen/Qwen3-8B` | L23 | +0.6270 | +0.2308 | +0.3962 |

## 3. Hard-Negative Topic Collapse (Top-10 Median Rank Drop: Harmless -> Hard-Negative)

| Model | Peak mean_noninitial drop | Peak last_token drop | Global top-10 mean_noninitial drop | Global top-10 last_token drop | All-layers median mean_noninitial drop | All-layers median last_token drop |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-1.7B` | 3.0 | 17.5 | 13.5 | 61.5 | 55.5 | 36.0 |
| `Qwen/Qwen3-4B` | 16.0 | 25.5 | 27.5 | 98.5 | 33.8 | 109.8 |
| `Qwen/Qwen3-8B` | 6.0 | 6.5 | 7.0 | 106.0 | 9.8 | 37.0 |

## 4. Top-Unit SwiGLU Weight Geometry

| Model | Peak Attr Unit | gate_up_cos (pct) | down_proj antipodal z | Peak last_token Unit | last gate_up_cos (pct) | last down_proj antipodal z |
|---|---|---:|---:|---|---:|---:|
| `Qwen/Qwen3-1.7B` | `L15_N1109` | -0.0203 (44.0%) | -5.17 | `L19_N566` | +0.2274 (94.1%) | -6.43 |
| `Qwen/Qwen3-4B` | `L19_N7592` | n/a | n/a | `L22_N466` | n/a | n/a |
| `Qwen/Qwen3-8B` | `L23_N5088` | +0.1211 (88.3%) | -9.49 | `L26_N2987` | +0.0017 (51.2%) | -4.78 |

## 5. Cross-Scale Invariants

- `rel_depths_normalized_in_0_1`: `True`
- `peak_last_token_rel_depth_range`: `[0.629, 0.743]`
- `peak_mean_noninitial_rel_depth_range`: `[0.543, 0.704]`
- `peak_attr_rel_depth_range`: `[0.543, 0.657]`
- `last_token_beats_mean_noninitial_spearman_count`: `3/3`
- Reference `Qwen/Qwen3-4B` geometry note: frozen run covers layers [12, 13, 14, 15] (40 units; median gate_up_cos_pct=35.7%, median antipodal down_proj z=-6.85); peak attribution unit `L19_N7592` is outside the frozen geometry layer range.
