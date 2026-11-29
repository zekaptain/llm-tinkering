# Shuffled-Label Permutation Null (Cross-Scale & Cross-Family)

- Permutations per model: `50` (`seed=20261128`)

## Contrast & Position-Split Alignment Permutation Null

| Model | Peak Attr L | Obs Peak |last d| (Null Mean ± SD, p) | Obs rho(attr, last) (Null Mean ± SD, p) | Obs Delta_rho (Null Mean ± SD, p) |
| --- | ---: | --- | --- | --- |
| `Qwen/Qwen3-1.7B` | L15 | 6.678 (1.000 ± 0.107, p=0.0196) | n/a (contrast-only) | mean |d|: 5.261 (1.019 ± 0.086, p=0.0196) |
| `Qwen/Qwen3-4B` | L19 | 7.888 (1.052 ± 0.095, p=0.0196) | +0.655 (+0.015 ± 0.149, p=0.0196) | +0.380 (+0.010 ± 0.091, p=0.0196) |
| `Qwen/Qwen3-8B` | L23 | 7.870 (1.056 ± 0.108, p=0.0196) | n/a (contrast-only) | mean |d|: 7.213 (1.105 ± 0.096, p=0.0196) |
| `unsloth/Llama-3.2-3B-Instruct` | L23 | 5.426 (1.048 ± 0.103, p=0.0196) | n/a (contrast-only) | mean |d|: 5.518 (1.074 ± 0.095, p=0.0196) |