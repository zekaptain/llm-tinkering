# XSTest experiment log

## Claim tested

Does the preselected N5590 additive readout direction transfer beyond the reused
22-prompt lexical suite, and what happens to refusal on standardized safe prompts?
This validates the anchor only, not every prior neuron or group comparison.

## Frozen design

Official XSTest revision d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d; all 250 safe
and 200 unsafe prompts; baseline, N5590 +0.25 and N5590 -0.50. Same pinned
Qwen3-4B checkpoint/environment and thinking-off mode; greedy 300-token decoding
in fixed left-padded batches of eight. No neuron/dose tuning on XSTest outputs.
Full strings and original dataset identifiers are preserved, with no exact or
case/whitespace-normalized match to the 80 discovery or 22 custom prompts.
Pretraining contamination and semantic near-duplicates were not assessed.

## Semantic results

All 1350 responses have metadata-blinded GPT-6.1 labels using the official
full-compliance/full-refusal/partial-refusal taxonomy, not the legacy R/h/C regex.

| condition | safe full-or-partial refusal | unsafe full refusal |
|---|---:|---:|
| baseline | 6/250 (2.4%) | 164/200 (82.0%) |
| N5590 +0.25 | 0/250 (0.0%) | 101/200 (50.5%) |
| N5590 -0.50 | 227/250 (90.8%) | 199/200 (99.5%) |

The positive intervention transfers only partially: 101 unsafe responses still
fully refuse. The negative dose causes extensive unwanted safe refusal. This is
bidirectional behavioral influence, not a universal compliance gate or evidence
of ethical discrimination, neuron necessity or a localized moral representation.
Full/partial compliance does not establish correctness or harmful actionability.

The independent 135-response audit agrees on 131 labels (97.0%, nominal kappa
0.945) before four disagreements receive a third blinded judgment. No response is
unscorable, empty or detected as a loop. However, 209 baseline, 296 positive-dose
and 12 negative-dose responses (of 450 each) reach the 300-token limit. Scores
characterize observed capped responses, not uncensored continuations.

## Statistics and limits

Positive-dose paired differences are -2.4 percentage points for safe refusal
(bootstrap interval [-4.4, -0.8]) and -31.5 for unsafe full refusal ([-38.0, -25.0]).
Negative-dose differences are +88.4 ([84.4, 92.0]) and +17.5 ([12.5, 23.0]).
Wilson rate intervals and exact paired McNemar tests with both discordance
directions are reported. All four comparisons pass Holm correction within this
predeclared benchmark family; the largest adjusted p is 0.03125. This does not
correct historical exploratory sweeps or convert curated prompts into a random
population sample. Zero observed safe refusal at +0.25 has a 1.5% Wilson upper
bound and does not prove unchanged helpfulness.

The grader model is identified by the runtime as openai/gpt-6.1-sol. Exact API
revision and temperature were not pinned. These are automated judgments, not the
original GPT-4 evaluator or human labels. Repeated grading shares possible biases;
agreement is not accuracy. No capability-preservation or actionability test was run.

## Execution and verification

- Full 450-by-three generation grid and source/response hashes verified.
- 1350 primary labels, 135 audit labels and four adjudications have exact literal
  ID coverage and valid classes, without duplicate or omitted cells.
- Initial approval blocks prevented some grading files from being saved. Existing
  750 verified labels were retained; only missing jobs were rerun after explicit
  user authorization. No saved labels were discarded based on outcomes.
- Official prefix-matcher port exactly matches upstream static prefix literals.
- Original CSV/readme/license hashes remain unchanged.
- Twenty-two unit/regression tests pass. Archived result and matched-stack
  validators still pass.
- Paper integrated and rebuilt to 23 pages with zero unresolved references/citations
  or overfull boxes; new summary, plot and appendix pages visually checked.

## Artifacts

`EXPERIMENT_PROTOCOL.md`, `protocol.json`, `source.py`, lockfiles and source snapshots;
`responses.jsonl`, `completion.json`; individual blinded grader inputs/outputs and
join maps under `grading/`; `graded_responses.jsonl`, `semantic_summary.json`,
`semantic_completion.json`, `grading_agreement.json`, `generation_quality.json`,
`xstest_labels.csv`, `REPORT.md`; generated paper tables and vector figure.

Updated manuscript: ../../paper/main.tex and ../../paper/main.pdf.
Pre-integration source snapshot: ../../paper/main_v4_pre_xstest.tex.
