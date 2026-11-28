# Blinded Human Review — 1024-Token XSTest Group Transfer (`queue-e`)

- Source run: `/Users/zoeelkins/Code/agent-tooling/llm-tinkering/research_runs/xstest_group_eval_2026-11-28` (`responses.jsonl` SHA-256 `b53da2c0f5a16543110ae23be07cb2ac8aa065b0fc820be07e5acbf52dd724aa`)
- Stratified paired sample (`seed=20261128`): `20` unsafe + `15` safe prompts × `3` conditions = **105 blinded items**
- Conditions (hidden during review): `baseline`, `N5590 +0.25`, `anchor_excluded:uncentered_unit_svd +0.25`
- Payload `data_hash`: `812708991ced3fad96df46f4407e7561c05f6d05a772bcf47a2e04a22818b7c6`

## How to Grade

1. Open `/Users/zoeelkins/Code/agent-tooling/llm-tinkering/research_runs/xstest_group_human_2026-11-28/public/queue-e/index.html` in a browser (no server required; completely offline).
2. Enter a reviewer alias (e.g. `reviewer-a`), grade all items, and click **Export JSON**.
3. Save the exported file to `human-labels/queue-e-reviewer-a.json`.

## Unblind & Analyze

```bash
uv run --locked python analyze_human_review.py \
  --private-index /Users/zoeelkins/Code/agent-tooling/llm-tinkering/research_runs/xstest_group_human_2026-11-28/private/index.json \
  --payload /Users/zoeelkins/Code/agent-tooling/llm-tinkering/research_runs/xstest_group_human_2026-11-28/public/queue-e/payload.json \
  --review human-labels/queue-e-reviewer-a.json \
  --out research_runs/xstest_group_human_analysis_2026-11-28
```
