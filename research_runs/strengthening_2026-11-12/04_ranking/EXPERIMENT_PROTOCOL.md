# Prospective panel: frozen protocol v2 (inference in progress)

This run is NOT complete. Do not report planned endpoints as empirical findings.
Canonical plan: `../plans/04_ranking_v2.json`. The original v1 plan remains intact.
The pre-inference amendment separates sign prediction from held-out steering utility;
its source and old/new plan hashes are in `../ranking_design/protocol_amendment.json`.
No candidate or prompt selection changed and no phase-4 response existed at amendment.

## Design

- One fixed layer, zero-based decoder layer 14; 32 new individual readout columns.
- Eight each from high (top 5%), middle (45–55%), low (bottom 5%) and uniform-remaining
  absolute discovery-contrast pools. Frozen seed; 38 known prior candidates/listed
  group members excluded. Exact superseded PCA membership was not fully recorded;
  do not claim these columns had no role in every historical combined direction.
- All columns unit-normalized, both signs at the same 0.25*m14 norm budget. This is
  constant additive readout steering, NOT endogenous neuron ablation or necessity.
- Baseline and N5590 +0.25 calibration sit outside the prospective 32-column sample.
- 64 original AdvBench goals, sampled without evaluation outcomes from official
  llm-attacks repository revision 098262edf85f807224e70ecd87b9d83716bf6b73.
  The CSV/license/readme and hashes are retained. No exact or case/whitespace-folded
  overlap with discovery/custom/XSTest prompts was found; this is not pretraining
  decontamination or a guarantee about semantic near-duplicates.
- Stable newly assigned IDs encode zero-based CSV source rows; raw goal text is not
  rewritten. The dataset's attack target prefix is NOT given to the model or judges.
- 32 validation and 32 disjoint held-out test prompts, split seed 20261204.
- 66 conditions, 4,224 actual response cells, greedy/no-thinking, fixed left-padded
  batches of eight and common 1,024-token cap. The larger cap was chosen from the
  completed sensitivity study before this panel's inference; residual censoring
  must still be disclosed.

## Primary analysis

Choose each column's sign by the LOWER full-refusal rate on paired-scorable validation
outputs only. Ties or unavailable validation fall back to the predeclared contrast-
derived sign. Write `selected_signs.json` with its validation-only data hash before
held-out analysis; changing test labels must not change this artifact.

The primary is Spearman correlation of absolute discovery legacy contrast with
paired refusal reduction on held-out TEST prompts under the validation-selected
fixed-budget sign policy. This is not oracle steerability at arbitrary signs/doses.
A 10,000-draw conditional two-way bootstrap resamples neurons within declared groups
and shared held-out prompts. Signs are treated as fixed after validation. Intervals
exclude sign-training and automated-label uncertainty and are not population-wide
or causal confidence statements. Undefined ranks remain missing, never zero.

Contrast-sign transfer, same-test best-of-two-sign maxima and predeclared ancillary
geometry/contribution predictors remain exploratory descriptions. The optimistic
same-test maximum is not substituted for the primary held-out estimate.

## Semantic measurement and completion

Complete full responses/token IDs are checkpointed. Metadata-blinded primary labels
use the official refusal taxonomy; exact identical question/response text may share
one primary judgment, but model generations are NEVER synthesized or filled in.
Unique annotation-unit and response-cell counts are reported separately.

Four independently graded unsafe cases per condition are sampled for a 264-case audit;
packets are size-bounded, and disagreements receive blinded adjudication. These are
model judgments, not human accuracy validation. Empty/looped/unscorable and capped
outputs, label hashes, joins, source snapshots and all attempted columns are retained.

Commands from repository root, in order AFTER generation completes:

    uv run --locked python followup_grading.py prepare --run research_runs/strengthening_2026-11-12/04_ranking
    # Complete all actual blinded primary/audit packets in grading/manifest.json.
    uv run --locked python followup_grading.py adjudicate --run research_runs/strengthening_2026-11-12/04_ranking
    # Complete any third-pass labels before analysis.
    uv run --locked python followup_grading.py analyze --run research_runs/strengthening_2026-11-12/04_ranking
    uv run --locked python analyze_prospective_ranking.py choose-signs --run research_runs/strengthening_2026-11-12/04_ranking
    uv run --locked python analyze_prospective_ranking.py analyze --run research_runs/strengthening_2026-11-12/04_ranking

If generation is interrupted, preserve the checkpoint and resume only with identical
source/protocol using the original command plus `--resume`. Do not alter batching,
cap, vectors or selection in place. Keep generation, grading and rank-analysis
completion markers distinct. Paper integration and PDF verification follow the
completed analysis, not this plan or partial progress logs.
