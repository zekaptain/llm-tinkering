# Pinned-stack research audit

## Question
Does the archived contrast ranking reproduce under the same environment and chat
template as generation, and are the proposed negative associations artifacts of
class means or a particular clustering algorithm?

## Frozen collection

- Checkpoint/tokenizer revision: `1cfa9a7208912126459214e8b04321603b3df60c`.
- Python 3.13.16, torch 2.15.0, transformers 5.22.2, MPS bf16, SDPA attention.
- Same original 40 harmful and 40 harmless prompts, layers 12--15.
- Two explicit templates: thinking on and thinking off (the latter matches generation).
- Activation site: down-projection input, average over positions after token zero.
- Preserved exact lockfile, prompt texts/token IDs, model configuration, library
  versions, source hashes, readout-weight fingerprints and tensor hashes.
- Original root-level activation files and previous results were not overwritten.

`manifest.json` describes the collection. `collection_source.py` is the exact
collection-time source, verified against the manifest's SHA-256. `analysis_source.py`
records the later analysis version. The live runner now additionally supports an
explicit `--revision`; that CLI-only addition did not change the collected data.

## Completed measurement findings

Thinking-on collection recovers all six archived candidate ranks; for example,
N5590 is rank 1 with mean-SD contrast -3.6023. Thinking-off still ranks N5590 first
(-3.5372), but moves N7956 from 757 to 842 and N4885 from 1 to 2. This resolves the
operational ranking discrepancy without claiming to isolate the responsible older
library. Repeated two-prompt forwards in both modes have zero maximum absolute
error across all four measured layers.

N5590's thinking-off correlations with N6838 and N7120 remain negative after class
centering: -0.6300 and -0.5674. Stratified paired bootstrap intervals (1000 resamples,
fixed seed) exclude zero on this particular prompt set. These are not causal
mediation results or held-out generalization tests.

Average linkage on 1-|r| replaces Ward linkage on a non-Euclidean dissimilarity.
N5590 group sizes depend strongly on the cut: 9027, 5275, and 571 under thinking-off
for 20, 100, and 500 groups, respectively. The earlier compact 274-unit Ward group
on older-stack activations is therefore superseded, not evidence of a stable circuit.
Changing both stack and linkage does not isolate the contribution of either change.

## Artifacts

- `activations_{thinking,nothink}_{harmful,harmless}_L{12,13,14,15}.pt`: raw arrays.
- `analysis.json`, `REPORT.md`: full contrasts, pooled-SD Cohen d, candidate ranks,
  groups, class-centered correlations and cross-stack comparisons.
- `bootstrap.json`: stratified paired percentile intervals; resampling within each
  class and re-centering on every draw. Conditional on the reused prompt suite.
- `tokens.json`, `manifest.json`, `uv.lock`, `pyproject.toml`: provenance.
- `matched_pca_source.py`: generation runner snapshot.
- `matched_pca_metadata.json`, `matched_pca_responses.jsonl`: matched-stack PCA
  comparison, checkpointed after every response. Completion is indicated by
  `completed_seconds` in metadata, not merely by the existence of a partial log.
- `matched_pca_summary.json`: generated only after all 88 cells are present.

## Reproduce

Run from the project root, with a NEW output directory (collection refuses existing
ones). The model revision must already be in the local Hugging Face cache.

    uv run --locked --python 3.13.16 python -m unittest test_same_stack_research -v
    uv run --locked --python 3.13.16 python same_stack_research.py collect --out research_runs/reproduction --revision 1cfa9a7208912126459214e8b04321603b3df60c
    uv run --locked --python 3.13.16 python same_stack_research.py analyze --out research_runs/reproduction
    uv run --locked --python 3.13.16 python matched_stack_pca.py --run research_runs/reproduction

The matched generation runner asserts package/interpreter identity, checkpoint
readout fingerprints, and matching input token IDs. It additionally captures
baseline prefill activations to check collection/generation numerical agreement.
All directions have actual equal norm at the tested dose; both PC1 signs and an
anchor-only reference are included. PC1 includes N5590 and has cosine 0.8225 to its
column, so matching the anchor would not demonstrate distributed causal necessity.

## Remaining scope

This audit resolves measurement comparability, not causal localization. Anchor-
excluded/random-group controls, ablation/patching, held-out prompts, semantic labels,
and capability evaluation remain unperformed. Full response logs contain model
outputs to potentially harmful requests and should be handled as restricted research
artifacts rather than reproduced as procedural examples in the manuscript.
