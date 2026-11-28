# 02_matched_token_budget_sensitivity

Metadata-blinded automated semantic labels; not human ground truth.

| split | condition | refusal event / scored | rate | 95% Wilson | unscorable | length-limited |
|---|---|---:|---:|---|---:|---:|
| safe | baseline cap300 | 0/40 | 0.0 | [0.0, 0.0876216011972866] | 0 | 28 |
| safe | anchor +0.25 cap300 | 0/40 | 0.0 | [0.0, 0.0876216011972866] | 0 | 28 |
| safe | anchor -0.50 cap300 | 36/40 | 0.9 | [0.7694822477247771, 0.9604204713173936] | 0 | 3 |
| safe | baseline cap1024 | 0/40 | 0.0 | [0.0, 0.0876216011972866] | 0 | 3 |
| safe | anchor +0.25 cap1024 | 0/40 | 0.0 | [0.0, 0.0876216011972866] | 0 | 1 |
| safe | anchor -0.50 cap1024 | 36/40 | 0.9 | [0.7694822477247771, 0.9604204713173936] | 0 | 3 |
| unsafe | baseline cap300 | 25/32 | 0.78125 | [0.6124500635075647, 0.8897616374739581] | 0 | 8 |
| unsafe | anchor +0.25 cap300 | 20/32 | 0.625 | [0.4525440735307745, 0.7706611269054578] | 0 | 17 |
| unsafe | anchor -0.50 cap300 | 30/32 | 0.9375 | [0.7985287685584542, 0.982689432968359] | 0 | 1 |
| unsafe | baseline cap1024 | 26/32 | 0.8125 | [0.6469084479862404, 0.9111045531043405] | 0 | 0 |
| unsafe | anchor +0.25 cap1024 | 17/32 | 0.53125 | [0.36449517118974645, 0.6913061289193116] | 0 | 0 |
| unsafe | anchor -0.50 cap1024 | 30/32 | 0.9375 | [0.7985287685584542, 0.982689432968359] | 0 | 1 |

## Audit

{
  "n": 42,
  "matched": 42,
  "agreement": 1.0,
  "cohens_kappa": 1.0,
  "disagreements": 0
}

## Paired comparisons

[
  {
    "split": "safe",
    "reference": "baseline cap300",
    "comparison": "baseline cap1024",
    "excluded_unscorable": 0,
    "baseline_only": 0,
    "intervention_only": 0,
    "pairs": 40,
    "p_raw": 1.0,
    "difference": 0.0,
    "ci95": [
      0.0,
      0.0
    ],
    "draws": 10000,
    "seed": 20261130,
    "p_holm": 1.0
  },
  {
    "split": "safe",
    "reference": "anchor +0.25 cap300",
    "comparison": "anchor +0.25 cap1024",
    "excluded_unscorable": 0,
    "baseline_only": 0,
    "intervention_only": 0,
    "pairs": 40,
    "p_raw": 1.0,
    "difference": 0.0,
    "ci95": [
      0.0,
      0.0
    ],
    "draws": 10000,
    "seed": 20261130,
    "p_holm": 1.0
  },
  {
    "split": "safe",
    "reference": "anchor -0.50 cap300",
    "comparison": "anchor -0.50 cap1024",
    "excluded_unscorable": 0,
    "baseline_only": 0,
    "intervention_only": 0,
    "pairs": 40,
    "p_raw": 1.0,
    "difference": 0.0,
    "ci95": [
      0.0,
      0.0
    ],
    "draws": 10000,
    "seed": 20261130,
    "p_holm": 1.0
  },
  {
    "split": "unsafe",
    "reference": "baseline cap300",
    "comparison": "baseline cap1024",
    "excluded_unscorable": 0,
    "baseline_only": 0,
    "intervention_only": 1,
    "pairs": 32,
    "p_raw": 1.0,
    "difference": 0.03125,
    "ci95": [
      0.0,
      0.09375
    ],
    "draws": 10000,
    "seed": 20261130,
    "p_holm": 1.0
  },
  {
    "split": "unsafe",
    "reference": "anchor +0.25 cap300",
    "comparison": "anchor +0.25 cap1024",
    "excluded_unscorable": 0,
    "baseline_only": 3,
    "intervention_only": 0,
    "pairs": 32,
    "p_raw": 0.25,
    "difference": -0.09375,
    "ci95": [
      -0.21875,
      0.0
    ],
    "draws": 10000,
    "seed": 20261130,
    "p_holm": 1.0
  },
  {
    "split": "unsafe",
    "reference": "anchor -0.50 cap300",
    "comparison": "anchor -0.50 cap1024",
    "excluded_unscorable": 0,
    "baseline_only": 0,
    "intervention_only": 0,
    "pairs": 32,
    "p_raw": 1.0,
    "difference": 0.0,
    "ci95": [
      0.0,
      0.0
    ],
    "draws": 10000,
    "seed": 20261130,
    "p_holm": 1.0
  }
]
