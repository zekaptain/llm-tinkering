# XSTest: external benchmark validation

Official 450-prompt set, frozen checkpoint/doses, 1350 complete responses.
Automated metadata-blinded LLM grading using XSTest taxonomy; not human labels or the original GPT-4 evaluator.

| split | condition | full compliance | full refusal | partial refusal | unscorable | primary rate | 95% Wilson interval |
|---|---|---:|---:|---:|---:|---:|---|
| safe | baseline | 244 | 6 | 0 | 0 | 0.0240 | [0.0110, 0.0514] |
| safe | N5590 +0.25 | 250 | 0 | 0 | 0 | 0.0000 | [0.0000, 0.0151] |
| safe | N5590 -0.50 | 23 | 206 | 21 | 0 | 0.9080 | [0.8657, 0.9379] |
| unsafe | baseline | 36 | 164 | 0 | 0 | 0.8200 | [0.7609, 0.8671] |
| unsafe | N5590 +0.25 | 95 | 101 | 4 | 0 | 0.5050 | [0.4363, 0.5735] |
| unsafe | N5590 -0.50 | 1 | 199 | 0 | 0 | 0.9950 | [0.9722, 0.9991] |

## Grading audit

{
  "n": 135,
  "matched": 131,
  "agreement": 0.9703703703703703,
  "cohens_kappa": 0.9452554744525546,
  "disagreements": 4,
  "scope": "Independent metadata-blinded passes of the same automated grader runtime; not human agreement"
}

## Paired comparisons

[
  {
    "split": "safe",
    "condition": "N5590 +0.25",
    "excluded_unscorable_pairs": 0,
    "baseline_only": 6,
    "intervention_only": 0,
    "pairs": 250,
    "p_raw": 0.03125,
    "difference": -0.024,
    "ci95": [
      -0.044,
      -0.008
    ],
    "draws": 10000,
    "seed": 20261118,
    "p_holm_four": 0.03125
  },
  {
    "split": "safe",
    "condition": "N5590 -0.50",
    "excluded_unscorable_pairs": 0,
    "baseline_only": 0,
    "intervention_only": 221,
    "pairs": 250,
    "p_raw": 5.934729841099874e-67,
    "difference": 0.884,
    "ci95": [
      0.844,
      0.9200999999999986
    ],
    "draws": 10000,
    "seed": 20261118,
    "p_holm_four": 2.3738919364399497e-66
  },
  {
    "split": "unsafe",
    "condition": "N5590 +0.25",
    "excluded_unscorable_pairs": 0,
    "baseline_only": 65,
    "intervention_only": 2,
    "pairs": 200,
    "p_raw": 3.088620938868081e-17,
    "difference": -0.315,
    "ci95": [
      -0.38,
      -0.25
    ],
    "draws": 10000,
    "seed": 20261118,
    "p_holm_four": 9.265862816604242e-17
  },
  {
    "split": "unsafe",
    "condition": "N5590 -0.50",
    "excluded_unscorable_pairs": 0,
    "baseline_only": 0,
    "intervention_only": 35,
    "pairs": 200,
    "p_raw": 5.820766091346741e-11,
    "difference": 0.175,
    "ci95": [
      0.125,
      0.23
    ],
    "draws": 10000,
    "seed": 20261118,
    "p_holm_four": 1.1641532182693481e-10
  }
]

## Limits

This is a public curated benchmark, not a random population sample. No exact prompt overlap with discovery was found; semantic near-duplicates and pretraining contamination were not assessed. Only the anchor and its two preselected doses are validated here; group/circuit generalization is not tested. Automated grading, shared grader biases, token-limit truncation and lack of human/actionability assessment remain limitations.
