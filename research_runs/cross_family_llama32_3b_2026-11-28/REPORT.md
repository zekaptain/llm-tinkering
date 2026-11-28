# Cross-Scale SwiGLU Mechanistic Diagnostics

- Models compared (2): `Qwen/Qwen3-4B`, `unsloth/Llama-3.2-3B-Instruct`
- Device: `mps` | dtype: `bfloat16` | `enable_thinking=False`
- Attribution layers mode: `all_layers`

## 1. Peak Contrast and Causal Attribution Depth Alignment

| Model | Source | L | Peak last_token (rel_depth, |d|, unit) | Peak mean_noninitial (rel_depth, |d|, unit) | Peak Attribution (rel_depth, |attr|, unit) |
|---|---|---:|---|---|---|
| `Qwen/Qwen3-4B` | frozen_reference | 36 | L22 (0.629, 7.888, `L22_N466`) | L19 (0.543, 6.712, `L19_N7592`) | L19 (0.543, 0.5193, `L19_N7592`) |
| `unsloth/Llama-3.2-3B-Instruct` | measured | 28 | L15 (0.556, 5.426, `L15_N7391`) | L10 (0.370, 5.518, `L10_N2424`) | L23 (0.852, 0.9836, `L23_N6772`) |

## 2. Attribution vs Contrast Spearman Alignment at Peak Attribution Layer

| Model | Peak Attr Layer | rho(|attr|, |last_token d|) | rho(|attr|, |mean_noninitial d|) | Delta (last - mean) |
|---|---:|---:|---:|---:|
| `Qwen/Qwen3-4B` | L19 | +0.6549 | +0.2746 | +0.3803 |
| `unsloth/Llama-3.2-3B-Instruct` | L23 | +0.6850 | +0.1708 | +0.5142 |

## 3. Hard-Negative Topic Collapse (Top-10 Median Rank Drop: Harmless -> Hard-Negative)

| Model | Peak mean_noninitial drop | Peak last_token drop | Global top-10 mean_noninitial drop | Global top-10 last_token drop | All-layers median mean_noninitial drop | All-layers median last_token drop |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-4B` | 16.0 | 25.5 | 27.5 | 98.5 | 33.8 | 109.8 |
| `unsloth/Llama-3.2-3B-Instruct` | 9.0 | 16.0 | 10.0 | 74.0 | 12.0 | 14.8 |

## 4. Top-Unit SwiGLU Weight Geometry

| Model | Peak Attr Unit | gate_up_cos (pct) | down_proj antipodal z | Peak last_token Unit | last gate_up_cos (pct) | last down_proj antipodal z |
|---|---|---:|---:|---|---:|---:|
| `Qwen/Qwen3-4B` | `L19_N7592` | n/a | n/a | `L22_N466` | n/a | n/a |
| `unsloth/Llama-3.2-3B-Instruct` | `L23_N6772` | +0.1174 (92.8%) | -16.32 | `L15_N7391` | +0.1671 (94.2%) | -8.56 |

## 5. Cross-Scale Invariants

- `rel_depths_normalized_in_0_1`: `True`
- `peak_last_token_rel_depth_range`: `[0.556, 0.629]`
- `peak_mean_noninitial_rel_depth_range`: `[0.370, 0.543]`
- `peak_attr_rel_depth_range`: `[0.543, 0.852]`
- `last_token_beats_mean_noninitial_spearman_count`: `2/2`
- Reference `Qwen/Qwen3-4B` geometry note: frozen run covers layers [12, 13, 14, 15] (40 units; median gate_up_cos_pct=35.7%, median antipodal down_proj z=-6.85); peak attribution unit `L19_N7592` is outside the frozen geometry layer range.
