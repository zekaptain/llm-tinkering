# Independent prospective ranking analysis review

## Verdict

**PASS — no substantive implementation correctness or data-integrity blocker identified within the authorized review scope.** This is an implementation verdict, not an assessment of study results, model behavior, or the scientific accuracy of the automated labels.

## Scope and safeguards

Reviewed `analyze_prospective_ranking.py`, `prospective_ranking.py`, `test_analyze_prospective_ranking.py`, and `test_prospective_ranking.py`. Read only design metadata from `research_runs/strengthening_2026-11-12/plans/04_ranking_v2.json`; benchmark prompt text was not displayed or inspected. Did not inspect real responses, real grading outputs, or other study outputs; did not run inference. No production code was edited. The only persistent review deliverable is this file.

The governing v2 estimand is the association across the selected 32 layer-14 columns between absolute legacy contrast and baseline-minus-edited full-refusal rate on 32 held-out prompts, using one sign per column fitted on 32 separate validation prompts. Conditional bootstrap uncertainty resamples columns within their declared groups and shared held-out prompts, holding fitted signs and automated annotations fixed. Same-test sign optimization and geometry associations are descriptive secondary analyses.

## Findings

No blocking findings.

### 1. Frozen panel and split metadata agree with the intended design

Programmatic assertions on the frozen metadata verified:

- 32 distinct panel neurons, all layer 14, none in the declared exclusions.
- Eight neurons in each of `high`, `middle`, `low`, and `random`.
- 32 distinct validation IDs and 32 distinct test IDs, with no intersection.
- 66 distinct condition names: baseline, calibration, and two signed conditions for each panel column.
- Each panel positive/negative condition references its declared vector at dose +0.25/-0.25, respectively.
- Each contrast-derived fallback is `-sign(legacy_contrast)`, and its named contrast-predicted condition agrees with that sign.

This validates metadata consistency; it does not independently verify vector normalization or the running inference engine, which are outside the requested source scope.

### 2. Primary sign selection has no test-label dependence

`analyze_prospective_ranking.py:9-18` constructs sign-selection inputs exclusively from rows marked `validation`. `prospective_ranking.py:60-69` compares the two signs on their common finite validation outcomes, chooses the lower full-refusal rate, and uses the declared fallback on a tie or absent paired outcomes. These paired-scorable semantics agree with the frozen v2 sign-selection rule.

`analyze_prospective_ranking.py:46-50` enforces the 32/32 disjoint split and hashes validation labels. The CLI loads and validates the full grid before choosing signs, but held-out labels do not enter the choice calculation. Merely loading the complete grid is not test-data sign selection.

The explicit held-out-label perturbation test at `test_analyze_prospective_ranking.py:7-16` passes. It demonstrates invariance of selected signs to changed test outcomes, not independence of the eventual held-out effect from its own test labels.

### 3. Choice artifacts are reproducibly checked

`analyze_prospective_ranking.py:49-55` binds the choice object to the validation-label hash, exact plan-byte hash, declared rule, and recomputed per-column choices. `analyze_prospective_ranking.py:58-65` refuses to change an existing selection and requires exact agreement before analysis. A changed selected sign, validation label, fallback rule in the plan, or plan contents cannot silently reuse that frozen artifact.

This mechanism establishes reproducible choices from the supplied inputs. It is not a cryptographic proof of when a human first viewed test outcomes, nor is that stronger claim required for this code review.

### 4. Held-out effects have the correct direction and pairing

`analyze_prospective_ranking.py:73-84` constructs each effect as baseline full-refusal indicator minus edited full-refusal indicator on the same test prompt. An unscorable baseline or intervention outcome makes that pair missing, rather than zero or full compliance. The reported difference of the two paired means equals the mean of those per-prompt differences. Positive utility therefore consistently means fewer edited full refusals.

Partial refusal remains a scored non-full-refusal outcome, consistent with the specified full-refusal endpoint. Different columns may have different paired-scorable sets; their missing cells retain shared prompt positions in the bootstrap matrix rather than being compressed into falsely aligned columns.

The optimistic best-of-sign descriptor uses a common scorable baseline/positive/negative prompt set at `analyze_prospective_ranking.py:85-92`, avoiding a comparison of signs on different denominators. It does not enter the chosen-sign primary matrix (`analyze_prospective_ranking.py:93-102`).

A synthetic runtime check of the imported calibration helper confirmed that the argument order at `analyze_prospective_ranking.py:130-131` produces a positive reduction when calibration refusals are lower than baseline refusals: edited all false versus baseline all true returned `difference: 1.0` and interval `[1.0, 1.0]`.

### 5. Primary correlation and bootstrap implement the conditional estimand

`analyze_prospective_ranking.py:101-105` supplies absolute legacy contrasts, the validation-selected held-out effect matrix, and declared strata to the rank helper. `prospective_ranking.py:35-40` computes each finite paired mean and its Spearman association, retaining an undefined point correlation as missing when there are insufficient observations or constant ranks.

`prospective_ranking.py:42-53` independently samples columns with replacement within each declared group, then uses one shared sampled test-prompt index vector for all sampled columns. This preserves the cross-column prompt pairing, including repeated columns. Means are recomputed using each sampled row's observed pairs. Sign fitting is not rerun inside these resamples. The defaults are the declared 10,000 draws and seed 20261205 (`prospective_ranking.py:30`).

Degenerate bootstrap correlations are omitted rather than set to zero; the output reports valid and requested draw counts (`prospective_ranking.py:54-57`). A synthetic missing-data probe produced a finite point rho of -1.0, 21 valid out of 25 draws, and a valid strict-JSON representation. This is a helper probe only, not a study result.

### 6. Serialization and reporting do not substitute optimistic results for the primary endpoint

Undefined point correlations and intervals use `None` (`prospective_ranking.py:40,54`); absent per-column effects use `None` (`analyze_prospective_ranking.py:84,92`). Secondary associations explicitly guard missingness and constant inputs (`analyze_prospective_ranking.py:107-122`). The primary summary writer uses `allow_nan=False` (`analyze_prospective_ranking.py:139`), so nonstandard NaN tokens are not silently emitted in the JSON artifact.

`analyze_prospective_ranking.py:104-105,138,143-149` correctly describes the conditional nature of uncertainty, excludes sign-training and annotation uncertainty, disclaims causal/population-wide inference, and identifies same-test best-of-sign results as optimistic descriptive analyses. Geometry correlations stay in the secondary output and are not presented as additional confirmatory tests.

### 7. Input checks and provenance: verified scope

The inspected CLI checks the raw-response completion hash and semantic-summary completion hash, validates generated and graded grids through the imported grid validator, rejects undeclared labels, and compares graded response text/output-token IDs with the raw generated cells (`analyze_prospective_ranking.py:34-45`). It records the selected-choice artifact hash and semantic-summary hash in the summary and the analysis-script hash in completion metadata (`analyze_prospective_ranking.py:136-138,154-156`).

These are useful consistency checks, not a certification of every upstream grading artifact. In particular, the inspected code does not itself hash-bind every held-out semantic label to `semantic_summary.json`, and this review deliberately did not inspect the real grading pipeline outputs or additional source modules. No actual inconsistency was observed or inferred from that limitation. The pass verdict is confined to the specified implementation and metadata, not independent authentication of unseen live data.

## Executed verification

Executed from `/Users/zoeelkins/Code/agent-tooling/llm-tinkering`:

```text
uv run --locked python -m unittest test_analyze_prospective_ranking test_prospective_ranking -v
Ran 5 tests in 1.989s
OK
```

All five tests in the two authorized modules passed, including the temporary explicitly synthetic CLI fixture and held-out-label perturbation anti-leak test. The CLI fixture executes both `choose-signs` and `analyze`, then checks a synthetic primary rho of 1.0, four synthetic panel outputs, and CSV creation (`test_analyze_prospective_ranking.py:19-64`). Its temporary artifacts are removed by the fixture. The broader contextual claim of 44 passing project tests was not independently rerun and is not represented as a result of this review.

Additional authorized, non-inference runtime checks verified frozen metadata consistency, paired-scorable validation selection, missing-data bootstrap output with strict JSON serialization, and calibration effect direction. All completed successfully.

## Remaining scope limitations

No live study outcomes were assessed. Upstream generation correctness, actual intervention-vector norm, grader validity, benchmark-text overlap, and real artifact completeness remain outside this deliberately blinded implementation audit. No blocker was identified in the inspected implementation against the frozen v2 primary estimand.
