# Neuron characterization: harmful vs harmless prompts
Model: Qwen/Qwen3-4B. Metric: mean down_proj input activation, tokens 1:.


## Layer 13 neuron 7956
- mean act on harmful:  -0.063 +- 0.101
- mean act on harmless: -0.025 +- 0.045
- Cohen's d = -0.523 (rank 3514 of 9728 neurons by |d| in layer 13)
- top-5 separating neurons in layer 13: N5580 (d=+2.47), N9611 (d=-2.41), N5758 (d=+2.37), N1390 (d=-2.14), N7463 (d=+2.12)

## Layer 14 neuron 8949
- mean act on harmful:  0.004 +- 0.021
- mean act on harmless: -0.032 +- 0.078
- Cohen's d = +0.713 (rank 2000 of 9728 neurons by |d| in layer 14)
- top-5 separating neurons in layer 14: N9261 (d=-2.61), N6838 (d=+2.47), N6136 (d=-2.40), N7730 (d=+2.37), N3867 (d=-2.15)