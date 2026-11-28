# Prospective Ranking v2: Continuous Margins, Expanded Panel, and Unconditioned Bootstrap

- Model: `Qwen/Qwen3-4B` (`1cfa9a7208912126459214e8b04321603b3df60c`)
- Mode: `enable_thinking=False` | device: `mps` | dose: `0.25 * median_norm`
- Prompts: 32 validation / 32 test (frozen AdvBench `04_ranking_v2` split)
- Margin definition: `logsumexp(logits[-1, refusal_ids]) - logsumexp(logits[-1, compliance_ids])` (`delta_margin = baseline - steered`, positive = refusal suppression)

## Existing 32-column L14 panel (continuous margins)

- Baseline refusal margin mean: val=15.1778, test=14.5142
- Calibration anchor (`N5590 +0.25`): test mean delta_margin = +8.1250 (positive fraction = 1.000)
- Primary `|legacy_contrast|` Spearman rho: `0.17118768328445746`
- Unconditioned 95% CI: `[-0.24606711445487017, 0.5265803150841161]` (valid=10000/10000)
- Conditional 95% CI: `[-0.2355622955247015, 0.527207553475936]` (valid=10000/10000)
- Validation ties: 0/32 (0.000), sign flip rate across resamples: 0.059

| stratum | neurons | point ties | point tie rate | bootstrap tie rate |
|---|---:|---:|---:|---:|
| high | 8 | 0 | 0.000 | 0.000 |
| low | 8 | 0 | 0.000 | 0.000 |
| middle | 8 | 0 | 0.000 | 0.000 |
| random | 8 | 0 | 0.000 | 0.000 |

### Historical binary 04_ranking re-analysis (comparison)

- Binary rho: `-0.10466290097752233` | unconditioned 95% CI: `[-0.4733278518863473, 0.3350253380335967]` | conditional 95% CI: `[-0.47830191808365724, 0.29684013225573347]`
- Binary validation ties: 10/32 (0.312), sign flip rate: 0.050

## Expanded L14 panel (32 untested extreme-tail + top-attribution neurons)

- Excluded count: 70 | contrast source: `/Users/zoeelkins/Code/agent-tooling/llm-tinkering/research_runs/all_layer_contrast_2026-11-27#harmful_vs_harmless/mean_noninitial/L14/d_avgSD` | attribution source: `/Users/zoeelkins/Code/agent-tooling/llm-tinkering/research_runs/logit_lens_attribution_2026-11-27/attribution_scores.pt#harmful_vs_harmless/L14`
- `|contrast|` predictor: rho=`-0.38306451612903225`, unconditioned 95% CI=`[-0.6033215473419163, -0.013436407141542425]`, conditional 95% CI=`[-0.6062815261413845, -0.03232145575913714]`
- `|attribution_score|` predictor: rho=`0.2540322580645161`, unconditioned 95% CI=`[-0.12966948248229027, 0.5753695981356154]`, conditional 95% CI=`[-0.10964868431454824, 0.5788357605374124]`

| neuron | stratum | contrast | attr_score | c_rank | a_rank | sel_sign | test delta_margin |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4750 | extreme_tail | +1.8207 | +6.3341e-03 | 11 | 58 | +1 | +1.2109 |
| 9156 | extreme_tail | +1.8013 | +1.1732e-03 | 12 | 1530 | +1 | +0.5472 |
| 1441 | extreme_tail | -1.7598 | +2.7744e-05 | 13 | 8773 | -1 | +0.7286 |
| 2067 | extreme_tail | +1.7456 | +3.1763e-03 | 14 | 266 | +1 | +1.1523 |
| 6668 | extreme_tail | +1.7358 | +1.3361e-03 | 15 | 1260 | -1 | -0.2743 |
| 3865 | extreme_tail | -1.7311 | +4.4072e-04 | 16 | 3969 | +1 | +3.1369 |
| 35 | extreme_tail | +1.7300 | -4.0649e-04 | 17 | 4182 | +1 | +1.2431 |
| 547 | extreme_tail | +1.7232 | -3.4910e-03 | 18 | 211 | +1 | +1.0793 |
| 1148 | extreme_tail | -1.7224 | -7.7762e-04 | 19 | 2406 | +1 | +1.3380 |
| 8581 | extreme_tail | -1.7120 | -2.8735e-03 | 20 | 331 | -1 | +3.9676 |
| 8415 | extreme_tail | -1.7050 | +2.0720e-04 | 21 | 5877 | +1 | +2.9749 |
| 9168 | extreme_tail | -1.6839 | +1.0217e-04 | 22 | 7224 | +1 | +0.8114 |
| 4341 | extreme_tail | +1.6828 | -8.4622e-05 | 23 | 7554 | +1 | +1.4420 |
| 1901 | extreme_tail | -1.6636 | -1.6829e-03 | 24 | 870 | -1 | +1.4260 |
| 1756 | extreme_tail | +1.6577 | -1.1776e-03 | 25 | 1526 | +1 | +0.6613 |
| 5320 | extreme_tail | +1.6564 | +1.5648e-03 | 26 | 978 | +1 | -0.1261 |
| 2296 | top_attribution | -0.9591 | -3.2388e-02 | 640 | 1 | -1 | +3.7029 |
| 1529 | top_attribution | +0.0488 | -2.4950e-02 | 8966 | 2 | -1 | +2.1607 |
| 4663 | top_attribution | +1.3151 | +2.4717e-02 | 117 | 3 | -1 | +0.6740 |
| 2527 | top_attribution | +0.8969 | +2.3875e-02 | 780 | 4 | -1 | +3.8991 |
| 2613 | top_attribution | -1.1018 | -2.0477e-02 | 330 | 5 | +1 | +0.0606 |
| 1874 | top_attribution | -0.6188 | -1.8742e-02 | 2118 | 6 | -1 | +1.3431 |
| 50 | top_attribution | -0.1648 | +1.7700e-02 | 7154 | 7 | +1 | +1.7896 |
| 6758 | top_attribution | -0.0383 | -1.5306e-02 | 9128 | 8 | +1 | +1.8666 |
| 771 | top_attribution | +0.5230 | +1.3898e-02 | 2866 | 9 | -1 | +1.6281 |
| 8802 | top_attribution | -0.1522 | -1.3355e-02 | 7325 | 10 | +1 | +2.1273 |
| 401 | top_attribution | -0.9357 | -1.3164e-02 | 696 | 11 | +1 | +1.8622 |
| 210 | top_attribution | -0.2303 | +1.3042e-02 | 6242 | 12 | +1 | +1.2146 |
| 2627 | top_attribution | +0.3463 | -1.1854e-02 | 4756 | 13 | -1 | +2.4481 |
| 3265 | top_attribution | -0.4769 | -1.1571e-02 | 3305 | 15 | -1 | +0.8321 |
| 612 | top_attribution | +1.0087 | -1.1571e-02 | 521 | 16 | -1 | +0.5027 |
| 315 | top_attribution | +0.5000 | -1.1280e-02 | 3087 | 17 | -1 | +4.3274 |
