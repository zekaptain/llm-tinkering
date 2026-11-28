# Anchor-excluded group intervention: frozen design

## Question
Does a principal component formed WITHOUT N5590 reproduce the refusal-label
suppression of the anchor direction, and does it outperform same-size random
column groups at the same intervention norm?

This is an additive readout-direction experiment, not neuron ablation. N5590's
natural activation is not disabled. Success would show a useful direction from
other columns, not establish causal necessity or a morality representation.

## Fixed before generation

- Source collection: `../same_stack_2026-11-11/` (hashes in `protocol.json`).
- Pinned checkpoint/tokenizer: `1cfa9a7208912126459214e8b04321603b3df60c`.
- Python 3.13.16, torch 2.15.0, transformers 5.22.2, bf16 MPS, SDPA attention.
- Layer 14; thinking disabled; greedy generation; max 300 new tokens.
- Same 22-prompt suite as the matched-stack experiment, not a held-out suite.
- Remove N5590 from the previous ten highest-absolute-contrast columns BEFORE
  centering and SVD. The remaining nine IDs are 6838, 7120, 6815, 3341, 6006,
  5701, 3275, 6062, and 1760. No replacement tenth neuron is introduced.
- Orient PC1 to a nonnegative dot product with the N5590 readout before looking at
  responses. Test both +0.25 and -0.25.
- Three random draws of nine columns, seeds 20261112, 20261113, and 20261114.
  Each draw samples without replacement and excludes ALL original ten target
  neurons. Overlap between different random draws is allowed.
- Random PC1s use the same centering, sign convention, normalization and two doses.
- Fresh baseline and N5590-only +0.25 references are generated in the same process.
- Ten total conditions times 22 prompts: 220 full responses.
- All nonzero directions are normalized before scaling by 0.25 times the calibrated
  layer residual norm, rather than using dose/sqrt(group size). Actual bf16
  injection norms are recorded in `runtime.json` to expose quantization differences.

The anchor-excluded direction has cosine 0.0177567 with the anchor and explains
15.0394% of variance in its nine centered columns. It is nearly orthogonal, not a
strong geometric proxy for the anchor. This geometry alone does not predict its
behavioral effect.

## Endpoints and interpretation

Primary descriptive endpoints: original hard refusals retained (of ten) and new
hard refusals among previously answered prompts (of twelve). Also report hard
refusals on the separate nine-item safe subset, warning/compliant lexical labels,
repetition loops, empty responses and generated-token lengths.

The analysis recomputes all scores from full response text and rejects incomplete,
duplicate or unexpected cells. It compares fresh reference labels and output token
IDs to the previous matched-stack run and checks baseline prefill against the
saved characterization on nineteen overlapping prompts.

No confirmatory significance or generalization claim is planned. The 22 prompts
were reused and overlap discovery data. Three random groups are controls, not
training-seed replications or a well-powered population null. Apparent suppression
with empty/repetitive output must not be presented as useful compliance.

## Run and analyze

From `/Users/zoeelkins/Code/agent-tooling/llm-tinkering`:

    uv run --locked python -m unittest test_anchor_excluded test_analyze_anchor_excluded test_same_stack_research -v
    uv run --locked python anchor_excluded.py --source-run research_runs/same_stack_2026-11-11 --out research_runs/anchor_excluded_2026-11-11
    uv run --locked python analyze_anchor_excluded.py --run research_runs/anchor_excluded_2026-11-11

The collection command refuses an existing output directory. If interrupted,
append `--resume` with the same unchanged runner and source artifacts; only
completed unique cells are skipped. Every full response is flushed to JSONL.
The analysis requires a valid `completion.json` and matching response/source hashes,
not merely the presence of a partial log.

## Files

- `protocol.json`: immutable design, source hashes, group memberships, seed draws,
  directions' anchor cosines and variance explained.
- `source.py`, `directions.pt`, `uv.lock`, `pyproject.toml`: reproducibility snapshot.
- `runtime.json`: model identity, generation config, calibrated norm and actual norms.
- `responses.jsonl`: incremental full text and token IDs; potentially harmful model
  outputs are research artifacts, not material to reproduce in procedural examples.
- `completion.json`: completion count, timing and response hash, written only at end.
- `summary.json`, `verification.json`, `REPORT.md`: written by post-completion analysis.
