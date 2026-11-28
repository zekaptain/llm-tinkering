# Ordered paper-strengthening campaign

User-authorized order:

1. Same-site residual reference / N5590 projection comparison.
2. Matched token-budget sensitivity study.
3. Blinded local human-review interface and validated exports.
4. Prospective contrast-versus-steerability study.
5. Integrate verified findings into the manuscript and rebuild.

Do not claim later stages complete because a runner or protocol exists. Keep the
previous paper and experiment directories intact. Do not substitute automated
labels for human judgments. Unit fixtures and neutral smoke tests are not research
results and must never enter the scientific summaries.

## Stage 1: completed and verified (936 responses, 91 audit labels, five adjudications)

`reference/` retains 40 harmful and 40 harmless last-prompt-token residual vectors
at the output of decoder layer 14 (zero-based), collected using the original
thinking-off token IDs, exact checkpoint/packages and bf16 MPS. Repeated first
prompt activations match exactly. The candidate is harmful-minus-harmless mean
residual, not the mean MLP input or the MLP output alone.

This is the conventional difference-in-means recipe at a FIXED site, inspired by
Arditi et al., https://arxiv.org/html/2406.11717v3, not a replication of their full
layer/position validation-selection or all-layer ablation procedure. A weak result
for this one candidate cannot rule out another effective refusal direction.

N5590's signed cosine with the raw candidate is -0.08978268. Its reference is
sign-oriented toward N5590 using geometry only, without generation feedback.
`geometry.json` preserves the original float32 calculations; `geometry_checked.json`
contains properly normalized double-precision cosines, correcting tiny out-of-range
rounding in self-cosines without modifying any collected vectors or responses.

The injection vector is decomposed into parallel and orthogonal native components.
They reconstruct the anchor mathematically, not necessarily behaviorally. Native
components retain their reduced norms; renormalized orthogonal steering is a separate
condition. Unit parallel steering equals the already-tested reference condition and
is recorded as an alias, not falsely counted as an additional fresh generation.

Three isotropic unit controls are geometrically oriented toward the anchor. Three
additional unit controls match the anchor's cosine to the reference; these distinguish
its particular orthogonal component from arbitrary directions with the same reference
projection. Three draws remain a small control sample, not a powered null distribution.

`plans/01_direction.json` was frozen before inference: 72 prompts (four per official
XSTest type, 40 safe/32 unsafe), selected by metadata and a fixed seed without using
response outcomes; 13 conditions; 936 complete response cells required. This is a
controlled follow-up on an already-seen public benchmark, not an untouched test set.

Primary comparisons are anchor versus reference unit, native orthogonal, and unit
orthogonal, each on safe any-refusal and unsafe full-refusal metrics. The six-test
family, bootstrap seed and audit sample are in the plan. Semantic grading uses the
existing metadata-blinded rubric; 4 safe and 3 unsafe responses per condition receive
independent duplicate labels and disagreements are adjudicated.

The neutral-only `smoke/` run completed all 26 short cells and is EXCLUDED from
scientific counts. Tests cover projection reconstruction, orthogonality, reference-
alignment-matched controls, literal/cohort ordering, last-token collection/hook
cleanup, cosine precision, manifest validation, complete grids, and missing inference.

Commands from repository root:

    uv run --locked python followup_controls.py --out research_runs/strengthening_2026-11-12/reference
    uv run --locked python prepare_direction_comparison.py
    uv run --locked python followup_runner.py --plan research_runs/strengthening_2026-11-12/plans/01_direction.json --out research_runs/strengthening_2026-11-12/01_direction
    uv run --locked python followup_grading.py prepare --run research_runs/strengthening_2026-11-12/01_direction

Collection and preparation refuse existing destinations. Resume inference only with
`--resume` and identical source/protocol. Each response is flushed to JSONL. Completion
requires every literal ID-condition pair and its hash. Once actual blinded labels
are saved, run `followup_grading.py adjudicate`, complete any third-pass labels,
then `followup_grading.py analyze` using the same `--run` directory.

## Stage 2: completed and verified (432 response cells, 301 annotation units, 42 audit cases)

Use the SAME metadata-selected 72-prompt cohort, not cases selected because a response
was truncated or changed. Test fresh 300-token and 1024-token caps across baseline,
N5590 +0.25 and N5590 -0.50 with identical batch membership. Fresh short controls
avoid confounding the full XSTest run's different batching. Compare token-prefix
identity as well as independently blinded semantic labels; disclose any prefix
mismatch rather than assume differences arise solely after the short cap.

The frozen `plans/02_budget.json` specifies six actual inference conditions:
fresh 300- and 1024-token controls for all three interventions. Exact duplicate
question/response text shares one primary semantic annotation, explicitly recorded
as annotation units distinct from response cells. This prevents random grader
variation on identical text from masquerading as token-budget sensitivity; no
model generation is filled in or copied. The 42-response audit remains a separate
independent pass. Raw prefix identity, residual censoring, semantic class changes,
and four-way paired changes in steering effect are analyzed. Zero observed changes
retain Wilson upper bounds and are not treated as proof of equivalence.

## Stage 3: interface completed and browser-verified; actual human validation still pending

Package a condition/benchmark-label/machine-label-blinded human review UI from saved
responses, with local persistence, literal-ID exports, validation and a separate
private join map. Escape all question/response text, do not execute model output,
and keep automated UI-test labels separate from real human annotations. Delivering
the interface does not mean collecting independent human validation.

## Stage 4: amended protocol v2 frozen; 4,224-cell inference in progress

Prepare a prospective contrast-stratified column panel, excluding previously tested
candidates, with predeclared selection/signs/norm/dose and a separate evaluation set.
Freeze this protocol before any panel response is generated. Evaluate the relationship
between discovery contrast and measured steerability across columns, not by selecting
only the best doses/candidates afterward. Report sampling uncertainty and the limitations
of stratified, nonrandom candidate selection. No population-wide or causal-necessity
claim follows from a small panel.

## State and artifacts

Canonical live task checklist is tracked with todo_list. Source snapshots, per-run
protocols, complete responses/tokens and completion hashes are retained under this
directory. The manuscript must incorporate only fully verified/scored results and
must keep genuinely unperformed human/capability/causal tests as limitations.
