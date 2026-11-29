# Contrast Is Not Control: Refusal Steering & Mechanistic Analysis in Qwen3

Reproducible codebase, frozen experimental artifacts, blinded human-review audit, and arXiv preprint (`paper/main.pdf`) investigating whether harmful-versus-harmless activation contrast identifies refusal-control MLP neurons in `Qwen3-4B`, `Qwen3-1.7B`, `Qwen3-8B`, and `Llama-3.2-3B-Instruct`.

## Key Findings

1. **Contrast is not control at layer 14:** On a pre-registered 32-column layer-14 panel evaluated on 64 frozen AdvBench goals, `|discovery contrast|` does not predict held-out refusal reduction ($\rho = -0.105$, 95% CI $[-0.487, +0.287]$ binary; $+0.171$, $[-0.246, +0.527]$ continuous). The single-neuron anchor `L14_N5590` is nearly orthogonal to the layer-14 difference-in-means refusal direction ($\cos = 0.0898$) and its orthogonal component carries the full effect.
2. **Causal attribution peaks at layers 19–22 and prospectively ranks steerability:** First-order logit-lens attribution patching peaks 5–16× higher in layers 19–22 than at layer 14. On an unburned 32-column layer-22 panel, `|attribution_score|` prospectively ranks held-out continuous-margin steering at **$\rho = +0.678$** (unconditioned 95% CI $[+0.502, +0.830]$), outperforming `|mean_noninitial contrast|` ($+0.430$) and `|last_token contrast|` ($+0.220$).
3. **Endogenous redundancy and two-stage token-scope dissociation:** Baseline unsafe prompts sit $+11.51$ nats deep in refusal space. Single-unit and progressive top-50 single-layer ablations across L14, L19, and L22 reduce margins by at most $2.58$ nats without changing generation refusal ($p_{\text{Holm}} = 1.0$). Token-scoped steering reveals that mid-depth `L14_N5590` depends on prefill tokens `1:-1` (`0/13 → 8/13` under `last_prompt_and_generation`), whereas deeper peak unit `L19_N7592` acts directly at the final decision token (`6/13` in both scopes).
4. **Pareto-dominant distributed group transfer on full 450-prompt XSTest (1024-tok):** Fixing centered unnormalized SVD to uncentered unit-norm SVD (`anchor_excluded:uncentered_unit_svd +0.25`, excluding `N5590`) strictly Pareto-dominates both `N5590 +0.25` and a size-matched random 9-column SVD null (`random_20261112:uncentered_unit_svd +0.25`): `17/200` vs `30/200` (`N5590`) and `63/200` (random null) official string unsafe refusals, `31/200` vs `61/200` and `109/200` (random null vs `116/200` baseline, $p=0.296$) legacy hard refusals, `0/250` safe over-refusals, and lower neutral-text KL (`0.0704` vs `0.1119` for `N5590` and `0.0900` for random SVD).
5. **Cross-scale & cross-family replication (4/4 models, 2 families) and blinded human audit:** Across `Qwen3-1.7B`, `4B`, `8B`, and `Llama-3.2-3B-Instruct`, `last_token` contrast beats `mean_noninitial` at the peak attribution layer by $+0.37$ to $+0.51$ Spearman points (`4/4` models), antipodal `down_proj` weight partners replicate ($z = -5.17$ to $-16.32$), and all 4 models beat 50/50 shuffled-label permutations ($p = 0.0196$). A 272-item blinded human review (`human-labels/`, 268 stratified items across Queues A–C) validates automated semantic grading at **95.5% raw agreement (Cohen's $\kappa = 0.914$)**.

## Repository Layout

- `paper/main.tex`, `paper/main.pdf`: 8-page arXiv preprint main body + references + organized Appendix (28 pages total).
- `paper/gen_*.py`, `paper/make_*figure*.py`: SHA-256-verified LaTeX table and vector PDF figure generators.
- `swiglu_geometry.py`, `all_layer_contrast.py`, `logit_lens_attribution.py`: Mechanistic weight, position-split contrast (with hard negatives), and attribution-patching diagnostics.
- `ablation_interventions.py`, `peak_ablation.py`, `scoped_steering_kl.py`, `peak_scoped_steering.py`: Endogenous zero/mean/top-$k$ ablation, token-scoped steering, and neutral-text KL/perplexity scorers.
- `prospective_ranking_v2.py`, `peak_prospective_ranking.py`, `uncentered_group_controls.py`, `xstest_group_eval.py`, `cross_scale_diagnostics.py`: Prospective ranking, uncentered unit-norm SVD group controls, full 1024-token XSTest transfer, and cross-scale Qwen3 diagnostics.
- `human_review.py`, `analyze_human_review.py`, `human-labels/`: Offline blinded human-review workbench, exports, and strict validation/unblinding pipeline.
- `research_runs/`: Immutable, SHA-256-manifested experimental summaries, reports, and logs (large `.pt` tensor dumps excluded from Git via `.gitignore`, reproducible from pinned scripts).
- `archive/`: Superseded early exploratory scripts preserved for provenance.

## Quick Verification & Paper Build (CPU-Only)

Requires [`uv`](https://docs.astral.sh/uv/) and TeX Live (`latexmk`):

```bash
# Run full CPU regression test suite (164 unit & Seam 1/2 tests, zero model downloads)
uv run --locked --with matplotlib python -m unittest discover -s . -p 'test_*.py'

# Regenerate SHA-256-verified Wave 1, Wave 2, and human-review tables & figures
uv run --locked python paper/gen_stage12.py
uv run --locked python paper/gen_mechanistic.py
uv run --locked python paper/gen_wave2.py
uv run --locked python paper/gen_human_table.py
uv run --locked --with matplotlib python paper/make_wave2_figures.py

# Compile arXiv preprint PDF
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex)
```

## Reproducing Pinned Model Runs (Apple Silicon MPS / CUDA)

All `Qwen/Qwen3-4B` runs default to pinned revision `1cfa9a7208912126459214e8b04321603b3df60c`, `bf16`, greedy decoding, and `enable_thinking=False`:

```bash
uv run --locked python swiglu_geometry.py --out research_runs/swiglu_geometry_repro
uv run --locked python all_layer_contrast.py --out research_runs/all_layer_contrast_repro
uv run --locked python logit_lens_attribution.py --out research_runs/logit_lens_attribution_repro
uv run --locked python peak_prospective_ranking.py --out research_runs/peak_prospective_ranking_L22_repro
uv run --locked python peak_ablation.py --out research_runs/peak_ablation_repro --gen-batch-size 16
uv run --locked python peak_scoped_steering.py --out research_runs/peak_scoped_steering_repro
uv run --locked python xstest_group_eval.py --out research_runs/xstest_group_eval_repro --batch-size 16
uv run --locked python cross_scale_diagnostics.py --out research_runs/cross_scale_diagnostics_repro
uv run --locked python cross_scale_diagnostics.py --models unsloth/Llama-3.2-3B-Instruct --out research_runs/cross_family_llama32_3b_repro
```
