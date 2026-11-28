# Same-stack activation audit

Model revision: 1cfa9a7208912126459214e8b04321603b3df60c
torch 2.15.0; transformers 5.22.2; mps bf16.
Both explicit thinking modes collected over the same 40+40 prompts; original artifacts preserved.
Average linkage on 1-|r|, 20 groups; all descriptors are in-sample.

| mode | neuron | mean-SD contrast | pooled Cohen d | rank | group size | group/layer contrast |
|---|---|---:|---:|---:|---:|---:|
| thinking | L12 N78 | -2.2579 | -2.0996 | 1 | 9042 | 1.022 |
| thinking | L13 N7956 | -0.8239 | -0.7604 | 757 | 9044 | 1.022 |
| thinking | L13 N4885 | +2.2729 | +2.2246 | 1 | 9044 | 1.022 |
| thinking | L14 N5590 | -3.6023 | -3.4098 | 1 | 9149 | 1.021 |
| thinking | L14 N8949 | +0.4311 | +0.4102 | 3677 | 9149 | 1.021 |
| thinking | L15 N9232 | +3.5465 | +2.7754 | 1 | 9117 | 1.025 |
| nothink | L12 N78 | -2.2610 | -2.1162 | 1 | 9070 | 1.023 |
| nothink | L13 N7956 | -0.8235 | -0.7600 | 842 | 9070 | 1.023 |
| nothink | L13 N4885 | +2.3066 | +2.2620 | 2 | 9070 | 1.023 |
| nothink | L14 N5590 | -3.5372 | -3.3785 | 1 | 9027 | 1.030 |
| nothink | L14 N8949 | +0.3917 | +0.3706 | 4198 | 9027 | 1.030 |
| nothink | L15 N9232 | +3.5433 | +2.7744 | 1 | 9160 | 1.023 |

## N5590 signed associations (raw / class-centered)

- thinking, N6838: -0.8568 / -0.6113
- thinking, N7120: -0.8651 / -0.5654
- nothink, N6838: -0.8678 / -0.6300
- nothink, N7120: -0.8719 / -0.5674
