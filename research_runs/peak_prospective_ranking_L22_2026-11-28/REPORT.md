# Peak-Layer Prospective Ranking (L22)

- Model: `Qwen/Qwen3-4B` (`1cfa9a7208912126459214e8b04321603b3df60c`)
- Dose: `+/-0.25` (layer median norm: `83.3019`)
- Excluded units: `[8056, 466]`
- Calibration anchor: `{'neuron': 8056, 'mean_delta_val_pos': -1.1191980979576461, 'mean_delta_val_neg': 3.114836513012002, 'mean_delta_test_pos': -1.504890903421061, 'mean_delta_test_neg': 2.93797969242883}`

## Head-to-Head Predictor Evaluation

| Predictor | Spearman rho | Unconditioned 95% CI | Conditional 95% CI |
| --- | ---: | --- | --- |
| `abs_attribution_score` | 0.6778 | [0.501551948377911, 0.8303338028342377] | [0.5042232661437095, 0.8296563082307372] |
| `abs_last_token_contrast` | 0.2196 | [-0.10450942996397543, 0.5295530554191076] | [-0.10658344906826406, 0.5285036506823735] |
| `abs_mean_noninitial_contrast` | 0.4300 | [0.15160287183068022, 0.6833816263481334] | [0.15226046151266687, 0.6840587419923836] |

## Per-Stratum Mean Best Test Delta Margin

- `attr_extreme`: `4.0434`
- `last_tok_extreme`: `2.1974`
- `mean_noninit_high`: `1.7179`
- `random`: `1.4407`
