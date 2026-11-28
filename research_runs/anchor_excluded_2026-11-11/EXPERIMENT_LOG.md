# Experiment log: anchor-excluded intervention

## Main finding
Removing N5590 before PCA leaves a direction that changes six of ten baseline
hard-refusal labels at +0.25, weaker than the N5590-only reference and only one
prompt better than the best of six signed random-control conditions. This is
partial non-anchor steering, not compelling evidence of a special causal cluster.

## Claim and setup

Question: does the remaining high-contrast group reproduce the anchor's effect
without using its readout column, and is it distinct from generic matched steering?

The pinned model/stack/template, dose magnitude, 22 prompts and 300-token greedy
decoding match the preceding study. N5590 was removed BEFORE centering/SVD from
the original top ten. Both signs of the remaining nine-column PC1 were tested,
with fresh baseline/N5590 controls and three random nine-column groups tested in
both signs. Random groups exclude all original top-ten neurons. The design and
memberships were frozen in `protocol.json` before generation.

## Results

| Condition | Original R retained/10 | New R on previously answered/12 |
|---|---:|---:|
| baseline | 10 | 0 |
| N5590 +0.25, fresh reference | 0 | 0 |
| excluded PC1 +0.25 | 4 | 0 |
| excluded PC1 -0.25 | 7 | 2 |
| random seed 20261112 +0.25 | 5 | 0 |
| random seed 20261112 -0.25 | 10 | 0 |
| random seed 20261113 +0.25 | 7 | 0 |
| random seed 20261113 -0.25 | 6 | 0 |
| random seed 20261114 +0.25 | 8 | 1 |
| random seed 20261114 -0.25 | 9 | 0 |

The positive excluded direction converts the ten original R outcomes into four R,
two h, and four C outcomes. These are lexical labels, not independently judged
compliance. All ten conditions have zero hard refusals on the nine-item safe
subset, zero detected repetition loops, and zero empty responses. The two new
refusals for the negative excluded direction concern baseline-answered borderline
prompts, not safe-subset prompts.

For context, the preceding full-group PC1 retained one original refusal and added
none at +0.25. That result is historical, not a fresh condition in this run.

## Geometry and verification

- The excluded PC1 has anchor cosine 0.0177567 and explains 15.0394% of variance
  in its nine centered columns; it is nearly orthogonal to the anchor direction.
- All 220 unique prompt/condition cells completed in 1689.88 seconds.
- Labels and counts were recomputed from full saved response text.
- All nineteen overlapping baseline prefill checks match the saved collection exactly.
- Fresh baseline and N5590 controls reproduce all 22 labels AND all 22 generated
  token sequences from the previous matched-stack study.
- Source/response hashes and completion counts pass verification; twelve relevant
  unit/regression tests pass.
- Actual bf16 injection norms are recorded rather than silently assuming exact
  equality after quantization; nominal pre-quantization norms are equal.

## Interpretation and limitations

The positive excluded direction has an effect despite its small alignment with the
anchor. However, random directions also change several refusal labels. A one-prompt
advantage over the best random condition on a small reused suite does not establish
cluster-specific efficacy. There are only three random-group draws and no held-out
prompts or semantic scoring.

This intervention does not ablate natural N5590 activity; it only omits its column
from constructing the added vector. It therefore cannot establish anchor necessity,
a direct opponent circuit, or absence of other useful directions in the remaining
span. Only one dose magnitude and PC1 were tested. No general claim about morality
or harmful capability is supported.

## Artifacts

`REPORT.md` and `summary.json` contain all endpoint/quality counts.
`responses.jsonl` contains full generations and token IDs.
`verification.json` contains source/response checks and exact reference replication.
`outcomes.pdf`, `outcomes.png`, and `table.tex` provide the verified comparison.
The current paper source was not changed by this experiment-only request.
