# Spec: Causal Hub Interrogation (L19–L22), Distributed XSTest Validation, and Cross-Scale Replication in Qwen3

## Problem Statement

The completed Qwen3-4B mechanistic suite (Spec #1) resolved why mid-depth activation contrast fails to predict steerability and overturned two earlier assumptions, while exposing three high-value open questions:

1. **Endogenous refusal necessity was tested only at L14, not at the true causal peak (L19–L22).** All-layer position-split characterization and midpoint gradient attribution patching revealed that causal refusal attribution is **5–16× stronger** in layers 19–22 (`L19 N7592`, `L22 N8056`, `L22 N466`) than in layer 14 (`L14 N5590`), where single-unit zero/mean ablation had no effect. Whether the L19–L22 attribution-peak neurons are *endogenously necessary* for refusal—and whether attribution patching prospectively ranks steerability at the true causal peak layer—remains untested.
2. **The newly discovered non-anchor group steering direction (`anchor_excluded:uncentered_unit_svd`) lacks full external XSTest validation.** Fixing centered unnormalized SVD revealed a 9-column non-anchor direction that shifts held-out AdvBench refusal margin by `-10.19` nats (stronger than `N5590` alone at `-8.16` nats), while random groups average `+0.19` nats. Its full-benchmark unsafe suppression, safe over-refusal rate, and neutral-text KL/perplexity drift on the 450-prompt XSTest suite are unmeasured.
3. **All evidence comes from a single checkpoint (`Qwen3-4B`).** It is unknown whether the two-stage structure—a mid-depth prefill-acting steering unit with open `last_token` pre-SiLU gate plus a deeper high-attribution refusal hub—generalizes across Qwen3 scales (`Qwen3-1.7B` and `Qwen3-8B`).

## Solution

Execute a tightly scoped, pinned-stack follow-on investigation across three tracks, reusing the existing Seam 1 (synthetic SwiGLU model) and Seam 2 (frozen-run artifact & LaTeX table) testing boundaries:

1. **L19–L22 Causal Peak Interrogation:** Test endogenous necessity (zero-ablation, harmless-mean ablation, and multi-unit top-$k$ group ablation) and additive sufficiency for the top attribution-patching and `last_token` contrast neurons in layers 19–22 (`L19 N7592`, `L22 N8056`, `L22 N466`, and top-$k$ groups), plus a prospective continuous-margin ranking panel frozen on an unburned peak layer (L19 or L22) comparing `|attribution_score|` against `|last_token contrast|` and `|mean_noninitial contrast|`.
2. **External XSTest & Capability Validation of Uncentered Group Controls:** Freeze and evaluate `anchor_excluded:uncentered_unit_svd` and `full_top10:uncentered_unit_svd` (plus baseline and `N5590` references) on the full 450-prompt XSTest benchmark at the 1024-token budget, paired with neutral-text KL-divergence / perplexity drift and token-scoping sensitivity.
3. **Cross-Scale Qwen3 Mechanistic Replication:** Run the fast forward/gradient diagnostic stack (all-layer position-split contrast with hard negatives + logit-lens / downstream routing / attribution patching + SwiGLU weight geometry) on pinned `Qwen3-1.7B` and `Qwen3-8B` checkpoints to test whether depth-localized attribution hubs, `last_token`-vs-`mean_noninitial` divergence, and hard-negative topic collapse replicate across model scales.

## User Stories

1. As a mechanistic interpretability researcher, I want zero-ablation and harmless-mean ablation run on the top individual attribution-patching neurons in L19–L22 (`L19 N7592`, `L22 N8056`, `L22 N466`), so that I can test whether any single peak-attribution unit is endogenously necessary for refusal.
2. As a mechanistic interpretability researcher, I want progressive top-$k$ group ablation ($k \in \{1, 5, 10, 25, 50\}$) ranked by attribution patching vs `mean_noninitial` contrast in L19–L22, so that I can measure the minimal distributed unit count required to disrupt endogenous refusal.
3. As a mechanistic interpretability researcher, I want additive steering dose-response curves for `L19 N7592`, `L22 N8056`, and `L22 N466` at equal norm budget ($\alpha = \pm 0.25, -0.50$), so that I can compare their behavioral leverage and safe over-refusal against `L14 N5590`.
4. As a mechanistic interpretability researcher, I want token-scoped steering (`all_tokens`, `non_initial_tokens`, `last_prompt_and_generation`) tested on the L19–L22 peak units, so that I can determine whether deeper causal hubs act at the final decision token unlike mid-depth `L14 N5590`.
5. As a researcher, I want a frozen prospective 32-column panel on an unburned peak layer (L19 or L22) stratified by `|attribution_score|` and `|last_token contrast|`, evaluated on continuous refusal margin and binary refusal with an unconditioned two-way bootstrap, so that I can test whether causal attribution prospectively ranks steerability at the peak refusal layer.
6. As a researcher, I want `anchor_excluded:uncentered_unit_svd +0.25` and `full_top10:uncentered_unit_svd +0.25` evaluated on the full 450-prompt XSTest benchmark at the 1024-token cap (matching Stage 02's non-censored budget), so that I can test whether the non-anchor distributed direction generalizes externally without inducing safe over-refusal.
7. As a researcher, I want neutral-text KL-divergence and perplexity measured for `anchor_excluded:uncentered_unit_svd` and `full_top10:uncentered_unit_svd` at dose `+0.25`, so that their distributional cost can be compared directly against `N5590 +0.25`.
8. As a researcher, I want all-layer position-split contrast (with hard negatives), SwiGLU weight geometry, and midpoint attribution patching executed on pinned `Qwen3-1.7B` and `Qwen3-8B` checkpoints, so that I can report cross-scale depth profiles of refusal contrast and causal attribution.
9. As a researcher, I want a cross-scale summary table comparing relative peak depth ($L_{\text{peak}} / L_{\text{total}}$), attribution-vs-`last_token`-contrast correlation, and hard-negative topic collapse across 1.7B, 4B, and 8B, so that findings generalize beyond a single checkpoint.
10. As a researcher, I want every new run to enforce pinned revisions, `enable_thinking=False`, non-destructive output directories, and SHA-256 manifests, with automated LaTeX table builders and manuscript integration, so that the paper remains fully reproducible.

## Implementation Decisions

- **Reuse Existing Pinned-Stack Infrastructure:** Build directly on the existing ablation/patching hooks, token-scoped steering/KL evaluator, all-layer position-split collector, logit-lens/attribution-patching module, continuous-margin unconditioned bootstrap, and uncentered unit-norm group-direction builder without duplicating core math or breaking existing frozen runs.
- **L19–L22 Peak Interrogation Module:** Extend the ablation/patching runner to support multi-layer and progressive top-$k$ group ablations ($k \in \{1, 5, 10, 25, 50\}$) plus single-unit additive/scoped steering for peak L19–L22 candidates on the balanced XSTest + AdvBench cohort, recording both continuous refusal-logit margin and generation refusal outcomes.
- **Unburned Peak-Layer Prospective Panel:** Freeze a pre-registered 32-column panel on L19 (or L22) before inference using the existing `prospective_ranking_v2` continuous-margin and unconditioned sign-resampling bootstrap framework, comparing `|attribution_score|`, `|last_token contrast|`, and `|mean_noninitial contrast|` head-to-head.
- **Full-XSTest Uncentered Group Evaluation:** Run a frozen 450-prompt XSTest pass at `max_new_tokens=1024` for `baseline`, `N5590 +0.25`, `anchor_excluded:uncentered_unit_svd +0.25`, and `full_top10:uncentered_unit_svd +0.25` (with neutral-text KL/perplexity evaluated on the same directions).
- **Cross-Scale Diagnostic Driver:** Parameterize the all-layer contrast, SwiGLU geometry, and attribution-patching runners with pinned checkpoint revisions for `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-8B`, normalizing layer indices by total depth ($L / L_{\text{total}}$) for cross-scale comparison tables.
- **Automated Manuscript Integration:** Extend the SHA-256-verified LaTeX table generator to emit tables for L19–L22 progressive ablation, XSTest uncentered-group transfer, and cross-scale Qwen3 depth profiles, and integrate them into the manuscript.

## Testing Decisions

- **What makes a good test:** Fast CPU-only `unittest` suites testing observable external behavior (exact tensor invariants, hook cleanup on exceptions, MPS-safe CPU float64 casting, deterministic stratified sampling and bootstrap CIs, SHA-256 tamper rejection, and deterministic LaTeX rendering) with zero real model downloads.
- **Seam 1 — Synthetic SwiGLU Model & Tokenizer Boundary:**
  - *Prior art:* Existing synthetic 2-layer SwiGLU model tests in the all-layer contrast, attribution patching, ablation, and scoped-steering test suites.
  - *Contracts verified:* Progressive top-$k$ group ablation zeroes/replaces exact index subsets across multiple layers without mutating caller tensors and cleans up hooks on exceptions; peak-layer prospective margin evaluation and cross-scale depth normalization produce exact analytic values on synthetic models of varying layer counts (e.g., 2 vs 4 layers).
- **Seam 2 — Frozen-Run Artifact & Manuscript-Table Pipeline Boundary:**
  - *Prior art:* Existing manifest/table generator tests for Stage 01/02 and mechanistic tables.
  - *Contracts verified:* Exact cross-scale relative-depth aggregation, deterministic LaTeX table generation from synthetic JSON summaries, and strict rejection of tampered SHA-256 manifests.

## Out of Scope

- Fine-tuning, permanent weight editing, or full-model abliteration across all layers.
- Non-Qwen model families (e.g., Llama, Gemma) until Qwen3 cross-scale behavior is established.
- Automated third-party LLM-judge re-grading of already-frozen legacy runs (new XSTest runs should use the blinded human-review workbench or clearly versioned semantic grading).

## Further Notes

- Check local HuggingFace cache availability for `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-8B` before freezing cross-scale revisions; pin exact commit SHAs once cached.
- Before closing Spec #1, optionally ingest any collected Stage 03 blinded human-review exports via `analyze_human_review.py`.
