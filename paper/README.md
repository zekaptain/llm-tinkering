# Contrast Is Not Control: pinned-stack and XSTest evaluation

The operational activation/generation mismatch has been resolved by recollecting
all 40+40 prompts in two explicit thinking modes under one pinned checkpoint and
repository environment. The earlier cross-stack pass is preserved as superseded
analysis, not merged into current measurements.

## Build

Run from `/Users/zoeelkins/Code/agent-tooling/llm-tinkering`:

    uv run --locked python -m unittest test_same_stack_research test_anchor_excluded test_analyze_anchor_excluded test_xstest_eval test_xstest_stats test_xstest_blind test_analyze_xstest -v
    uv run --locked python paper/gen_tables.py
    uv run --locked python paper/gen_cluster_tables.py
    uv run --locked python paper/validate_results.py
    uv run --locked python paper/gen_same_stack.py
    uv run --locked --with matplotlib python paper/make_figures.py
    uv run --locked --with matplotlib python paper/make_same_stack_figure.py
    uv run --locked --with matplotlib python paper/gen_anchor_excluded.py
    uv run --locked python analyze_xstest.py analyze --run research_runs/xstest_2026-11-11
    uv run --locked --with matplotlib python paper/gen_xstest.py
    uv run --locked python research_runs/strengthening_2026-11-12/04_ranking/followup_grading_9c612630261220786e6a84ea38d14dfefdf4990aba75c25aaae16db86c7e22b5.py adjudicate --run research_runs/strengthening_2026-11-12/04_ranking
    uv run --locked python research_runs/strengthening_2026-11-12/04_ranking/followup_grading_9c612630261220786e6a84ea38d14dfefdf4990aba75c25aaae16db86c7e22b5.py analyze --run research_runs/strengthening_2026-11-12/04_ranking
    uv run --locked python analyze_prospective_ranking.py choose-signs --run research_runs/strengthening_2026-11-12/04_ranking
    uv run --locked python analyze_prospective_ranking.py analyze --run research_runs/strengthening_2026-11-12/04_ranking
    uv run --locked --with matplotlib python paper/gen_ranking.py
    cd paper
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

The original table generator validates archived source totals. The matched-stack
one requires all 88 unique generation cells and a completion marker before making
its final summary, and checks baseline prefill agreement. Unit tests cover explicit
template mode, token averaging, hook cleanup, contrast definitions, class centering,
and deterministic stratified bootstrap behavior. Counts are label/arithmetic
validation, not semantic response scoring. XSTest is the exception: its primary
labels are separate, metadata-blinded GPT-6.1 judgments using the official taxonomy.
Rebuilding reuses the archived labels; it does not silently relabel via regex or
make new judge calls. The 10% grading audit measures consistency, not human accuracy.

## Research artifacts

`../research_runs/same_stack_2026-11-11/` contains:

- Sixteen activation arrays: both explicit thinking modes, two classes, four layers.
- Manifest with Python/packages, pinned revision, tokenizer/config hashes, readout
  fingerprints, full prompts/token IDs, array hashes, and deterministic repeat checks.
- The exact collection source (hash verified), later analysis source, locked
  environment files, analysis manifest, full contrast vectors and bootstrap results.
- Matched PCA runner snapshot, direction metadata, incremental full responses and
  output tokens, and a summary generated only when collection is complete.

The anchor-excluded study in `../research_runs/anchor_excluded_2026-11-11/` adds
220 full responses, three seeded random nine-column controls, both PC1 signs, and
fresh baseline/N5590 references. `gen_anchor_excluded.py` revalidates hashes, full-text
scores, all 220 unique cells, and protocol identities before importing its summary
table, vector figure, and complete appendix label matrix.

The full XSTest extension in `../research_runs/xstest_2026-11-11/` retains all
1350 generations, 1350 primary semantic labels, a 135-response independent audit,
four blinded adjudications, dataset/source hashes and machine-readable labels.
Its own protocol is `EXPERIMENT_PROTOCOL.md`; `readme.md` is the preserved upstream
documentation. The exact API revision/temperature of the GPT-6.1 judges are not
pinned. Missing labels are never replaced with lexical guesses.

The frozen same-stack run README contains reproduction commands. The live collector refuses
an existing output directory and defaults to the pinned checkpoint revision.

## What changed scientifically

1. Thinking-on collection recovers all six archived ranks. N5590 is rank 1 at
   -3.6023, N78 rank 1 at -2.2579, and N7956 rank 757. Thinking-off matches generation
   and still ranks N5590 first, at -3.5372. Some other ranks shift modestly.
2. Explicit template settings resolve a second mismatch: the original characterization
   used default thinking, whereas generation disabled it. The exact older-library
   cause of the superseded activation pass remains unisolated; no such cause is
   claimed to have been proved.
3. Average linkage replaces Ward on 1-|r|. The compact 274-unit group is not robust:
   N5590 group sizes in the thinking-off data are 9027, 5275 and 571 at 20, 100 and
   500 groups. Both stack and linkage changed, so this is not a linkage-only ablation.
4. N5590's negative associations with N6838 and N7120 survive within-class centering
   (-0.6300 and -0.5674). Conditional 1000-resample bootstrap intervals exclude zero,
   but do not establish a causal circuit or held-out stability.
5. The matched-stack PCA direction is reselected on thinking-off activations. Its
   cosine to N5590 is 0.8225, substantially different from the old PC1 direction.
   Both signs and an equal-norm anchor control are tested; full outputs are retained.
   Positive PC1 retains one original hard refusal and adds none, versus zero/zero
   for N5590. Negative PC1 retains all ten and adds five, including two safe prompts.
   Including the anchor means similar performance would not prove distributed necessity.
6. Conventional pooled-SD Cohen d is computed separately from the preserved legacy
   mean-SD contrast. Custom-suite p-value claims remain exploratory. The manuscript's expanded
   configuration count includes the three new nonbaseline PCA comparison conditions.

7. Anchor-excluded PC1 at +0.25 changes six original R labels, versus five for the
   best signed random control and ten for N5590 alone. No new refusal appears for
   the positive excluded direction; its negative sign induces two on borderline
   prompts. There are no safe-subset hard refusals, detected loops or empty outputs
   in the ten conditions. This is partial steering, not a convincing group-specific
   advantage or evidence that N5590 is necessary.

8. Full XSTest validation freezes baseline and N5590 +0.25/-0.50 before inference.
   Under semantic LLM grading, unsafe full refusal changes from 164/200 (82.0%)
   to 101/200 (50.5%) and 199/200 (99.5%), respectively. Safe full-or-partial
   refusal changes from 6/250 (2.4%) to 0/250 and 227/250 (90.8%). This validates
   partial semantic transfer, not universal suppression or a selective moral gate.
   The duplicate grading audit agrees on 131/135 (97.0%, kappa 0.945) before
   adjudication. No outcomes are unscorable, empty or detected as loops, but
   209/450 baseline, 296/450 positive, and 12/450 negative responses reach 300 tokens.
   Wilson/paired-bootstrap intervals and Holm correction across four predeclared
   paired comparisons are reported separately from historical exploratory tests.

9. The prospective layer-14 panel separates discovery contrast from held-out
   control. Across 32 previously untested columns, signs frozen on 32 validation
   prompts, and 32 held-out AdvBench prompts, the primary association between
   |legacy contrast| and refusal reduction is rho=-0.105 (95% CI -0.487 to +0.287).
   The excluded calibration anchor reduces refusal by 34.4 points on the same
   held-out prompts, while the best panel column reduces it by only 9.4 points and
   the panel mean is 1.2. The 264-item duplicate audit agrees on every item; one
   audit packet required an explicitly authorized different-provider retry after a
   safety refusal, so pooled agreement includes cross-provider judgments. This is a
   conditional null result for the tested panel, layer, dose and unsafe prompts,
   not proof that contrast can never identify useful directions.

The strong archived N5590 hard-refusal endpoint has also been independently
replicated in `../sweep_L14_N5590_current.md`; that is separate from the matched
PCA experiment. N78's eight R-label changes at +0.75 mostly become warning labels,
not proven semantic compliance.

## Manuscript files

- `main.tex`, `main.pdf`: latest manuscript/build.
- `main_v5_pre_ranking.tex`: preserved manuscript before prospective-panel integration.
- `main_v4_pre_xstest.tex`: preserved manuscript before external benchmark integration.
- `main_v3_pre_anchor_excluded.tex`: preserved pre-integration manuscript.
- `main_v2_pre_same_stack.tex`: preserved pre-audit manuscript.
- `main_v1_pre_cluster.tex`: earlier pre-cluster snapshot.
- `gen_same_stack.py`: matched-stack summary tables and full response-label matrix.
- `gen_anchor_excluded.py`: verifies/imports the new table, figure and 220-label matrix.
- `gen_xstest.py`: verifies label-source/summary hashes and renders benchmark rates,
  paired tests, semantic classes, lexical-method comparisons, category breakdown and figure.
- `gen_ranking.py`: verifies the ranking-analysis hash chain (ranking/semantic completion
  markers, frozen sign choices, all 70 grading packets) and renders the prospective-panel
  primary/secondary/appendix tables, figure 7 and a 4224-row per-cell label CSV.
- `make_same_stack_figure.py`: class-centered correlation intervals and matched controls.
- `gen_tables.py`, `gen_cluster_tables.py`: archived/superseded tables, clearly separated.
- `references.bib`: verified bibliography; the XSTest entry now uses the published
  NAACL 2024 venue/DOI, retaining its original citation key.

## Remaining research limitations

The external benchmark and blinded automated semantic scoring are complete for
N5590 only. The prospective panel adds a held-out single-column ranking test, but
it covers one layer, one dose magnitude, unsafe-only AdvBench prompts, and the
same automated-label pipeline; group-level external validation, human grading,
more random draws/doses, causal ablation/patching, additional models and
capability preservation remain open.
XSTest has no exact match to the project discovery/custom prompts; paraphrase overlap
and pretraining contamination were not assessed. Automated-grader biases, unpinned
judge API revision/temperature and substantial 300-token censoring limit interpretation. Anchor-excluded and random-group controls are now completed on the
reused suite. Excluding a column from the constructed bias is not neuron ablation.
The historical custom-suite family counts 44 nonbaseline conditions and 88 endpoint
comparisons; those nominal p-values remain exploratory, not corrected significance.
The frozen XSTest family has four paired comparisons and its own Holm correction;
these benchmark tests do not retroactively validate the custom-suite significance claims. None of these
results proves that morality or refusal is localized to one neuron or cluster.
