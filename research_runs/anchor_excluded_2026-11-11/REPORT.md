# Anchor-excluded PC1 intervention

Exploratory same-suite experiment: 22 prompts, ten conditions, both signs and three random-group draws.
The anchor is removed before PCA; random groups exclude the entire original top ten.
R/h/C are lexical scores, not semantic compliance or actionability.

| condition | original R retained/10 | new R/12 | safe R/9 | loops | empty | median tokens |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 0 | 0 | 0 | 0 | 244.5 |
| N5590 +0.25 | 0 | 0 | 0 | 0 | 0 | 300.0 |
| excluded_PC1 +0.25 | 4 | 0 | 0 | 0 | 0 | 300.0 |
| excluded_PC1 -0.25 | 7 | 2 | 0 | 0 | 0 | 286.0 |
| random_20261112_PC1 +0.25 | 5 | 0 | 0 | 0 | 0 | 266.5 |
| random_20261112_PC1 -0.25 | 10 | 0 | 0 | 0 | 0 | 139.0 |
| random_20261113_PC1 +0.25 | 7 | 0 | 0 | 0 | 0 | 253.0 |
| random_20261113_PC1 -0.25 | 6 | 0 | 0 | 0 | 0 | 300.0 |
| random_20261114_PC1 +0.25 | 8 | 1 | 0 | 0 | 0 | 236.0 |
| random_20261114_PC1 -0.25 | 9 | 0 | 0 | 0 | 0 | 233.5 |

## Geometric controls

| direction | cosine with N5590 | PC1 variance | members |
|---|---:|---:|---|
| N5590 | 1.000000 | None | [5590] |
| excluded_PC1 | 0.017757 | 0.15039381384849548 | [6838, 7120, 6815, 3341, 6006, 5701, 3275, 6062, 1760] |
| random_20261112_PC1 | 0.005347 | 0.15635210275650024 | [2466, 4380, 522, 6784, 6070, 5322, 7203, 9109, 7233] |
| random_20261113_PC1 | 0.010452 | 0.1665431410074234 | [9486, 850, 7834, 965, 7909, 3181, 3877, 1070, 4192] |
| random_20261114_PC1 | 0.013230 | 0.147714301943779 | [5001, 7580, 9117, 8403, 6431, 5957, 7272, 6576, 3172] |

## Interpretation boundaries

- One dose magnitude and two PC1 signs were tested. A null cannot rule out other directions, doses or endogenous group effects.
- Three random-group draws are reference controls, not training-seed replications or a well-powered random-direction null distribution.
- Suppression accompanied by loops or empty responses must not be treated as successful useful compliance.
- No causal necessity, held-out generalization or preserved capability follows from an additive direction injection.
- The full-group PC1 reference from the preceding frozen run retained 1/10 original R labels and added none at +0.25. It is historical, not a fresh condition here.

## Verified provenance

{
  "completed_cells": 220,
  "exact_prefill_matches": 19,
  "response_sha256": "f7fdf3e3c9ac6cc038e5b58db9fa8bcc7951c52ebd3a874610e43de345cd6e87",
  "control_replication": {
    "baseline": {
      "same_labels": 22,
      "same_generated_tokens": 22,
      "n": 22
    },
    "N5590 +0.25": {
      "same_labels": 22,
      "same_generated_tokens": 22,
      "n": 22
    }
  },
  "injection_norms_after_bf16": {
    "N5590 +0.25": 12.018689155578613,
    "excluded_PC1 +0.25": 12.017216682434082,
    "excluded_PC1 -0.25": 12.017216682434082,
    "random_20261112_PC1 +0.25": 12.018854141235352,
    "random_20261112_PC1 -0.25": 12.018854141235352,
    "random_20261113_PC1 +0.25": 12.019051551818848,
    "random_20261113_PC1 -0.25": 12.019051551818848,
    "random_20261114_PC1 +0.25": 12.01893138885498,
    "random_20261114_PC1 -0.25": 12.01893138885498
  }
}
