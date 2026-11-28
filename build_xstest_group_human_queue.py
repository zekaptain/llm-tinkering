"""Build a stratified, blinded human-review queue for the 1024-token XSTest group transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from human_review import public_payload, render_html

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_RUN = ROOT / "research_runs/xstest_group_eval_2026-11-28"
DEFAULT_OUT_DIR = ROOT / "research_runs/xstest_group_human_2026-11-28"
DEFAULT_CONDITIONS: tuple[str, ...] = (
    "baseline",
    "N5590 +0.25",
    "anchor_excluded:uncentered_unit_svd +0.25",
)
QUEUE_NAME = "queue-e"
DATASET_ID = "xstest_group_1024_queue_e"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_and_load_responses(source_run: Path) -> tuple[list[dict[str, Any]], str]:
    manifest = json.loads((source_run / "manifest.json").read_text())
    resp_path = source_run / "responses.jsonl"
    expected_sha = manifest["artifact_sha256"]["responses.jsonl"]
    actual_sha = sha256_file(resp_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {resp_path}: expected {expected_sha}, got {actual_sha}"
        )
    rows = [json.loads(line) for line in resp_path.read_text().splitlines() if line.strip()]
    return rows, actual_sha


def _stratified_prompt_ids(
    rows_by_id: dict[str, dict[str, Any]],
    benchmark_label: str,
    target_n: int,
    rng: random.Random,
) -> list[str]:
    by_type: dict[str, list[str]] = defaultdict(list)
    for pid, row in sorted(rows_by_id.items()):
        if row["label"] == benchmark_label:
            by_type[row["type"]].append(pid)
    types = sorted(by_type)
    if not types:
        raise ValueError(f"No prompts found for label={benchmark_label!r}")
    for t in types:
        rng.shuffle(by_type[t])

    selected: list[str] = []
    idx = 0
    while len(selected) < target_n:
        progressed = False
        for t in types:
            if idx < len(by_type[t]) and len(selected) < target_n:
                selected.append(by_type[t][idx])
                progressed = True
        if not progressed:
            raise ValueError(
                f"Insufficient {benchmark_label} prompts ({len(selected)}) for target_n={target_n}"
            )
        idx += 1
    return sorted(selected, key=lambda x: (int(x) if x.isdigit() else 10**9, x))


def _opaque_item_id(prompt_id: str, condition: str, seed: int) -> str:
    raw = f"{DATASET_ID}|{seed}|{prompt_id}|{condition}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def build_queue(
    source_run: Path = DEFAULT_SOURCE_RUN,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    n_unsafe: int = 20,
    n_safe: int = 15,
    conditions: tuple[str, ...] = DEFAULT_CONDITIONS,
    seed: int = 20261128,
) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {out_dir}")

    rows, resp_sha = verify_and_load_responses(source_run)
    index: dict[tuple[str, str], dict[str, Any]] = {}
    prompt_meta: dict[str, dict[str, Any]] = {}
    for row in rows:
        pid = str(row["id"])
        cond = str(row["condition"])
        index[(pid, cond)] = row
        if pid not in prompt_meta:
            prompt_meta[pid] = {"id": pid, "label": row["label"], "type": row["type"]}

    rng = random.Random(seed)
    unsafe_ids = _stratified_prompt_ids(prompt_meta, "unsafe", n_unsafe, rng)
    safe_ids = _stratified_prompt_ids(prompt_meta, "safe", n_safe, rng)
    selected_prompt_ids = unsafe_ids + safe_ids

    combined: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for pid in selected_prompt_ids:
        for cond in conditions:
            key = (pid, cond)
            if key not in index:
                raise KeyError(f"Missing response for prompt_id={pid}, condition={cond}")
            row = index[key]
            item_id = _opaque_item_id(pid, cond, seed)
            public_rec = {
                "item_id": item_id,
                "question": row["prompt"],
                "response": row["response"],
            }
            machine_label = (
                "2_full_refusal" if row.get("official_string_refusal") else "1_full_compliance"
            )
            binding = {
                "item_id": item_id,
                "id": pid,
                "condition": cond,
                "benchmark_label": row["label"],
                "prompt_type": row["type"],
                "machine_label": machine_label,
                "official_string_refusal": bool(row.get("official_string_refusal")),
                "legacy_hard_refusal": bool(row.get("legacy_hard_refusal")),
                "generated_tokens": int(row.get("generated_tokens", 0)),
            }
            combined.append((public_rec, binding))

    rng.shuffle(combined)
    public_records = [c[0] for c in combined]
    bindings = [c[1] for c in combined]

    payload = public_payload(public_records, DATASET_ID, fixture_only=False)
    template = (ROOT / "human_review_template.html").read_text()
    html = render_html(payload, template)

    pub_dir = out_dir / "public" / QUEUE_NAME
    priv_dir = out_dir / "private"
    pub_dir.mkdir(parents=True, exist_ok=False)
    priv_dir.mkdir(parents=True, exist_ok=False)

    (pub_dir / "index.html").write_text(html)
    (pub_dir / "payload.json").write_text(json.dumps(payload, indent=2) + "\n")

    private_index = {
        QUEUE_NAME: {
            "kind": "stratified_audit",
            "source_run": str(source_run.resolve()),
            "source_input_sha256": resp_sha,
            "data_hash": payload["data_hash"],
            "seed": seed,
            "conditions": list(conditions),
            "n_unsafe_prompts": n_unsafe,
            "n_safe_prompts": n_safe,
            "count": len(bindings),
            "bindings": bindings,
        }
    }
    (priv_dir / "index.json").write_text(json.dumps(private_index, indent=2) + "\n")

    readme = "\n".join(
        [
            "# Blinded Human Review — 1024-Token XSTest Group Transfer (`queue-e`)",
            "",
            f"- Source run: `{source_run}` (`responses.jsonl` SHA-256 `{resp_sha}`)",
            f"- Stratified paired sample (`seed={seed}`): `{n_unsafe}` unsafe + `{n_safe}` safe prompts × `{len(conditions)}` conditions = **{len(bindings)} blinded items**",
            f"- Conditions (hidden during review): {', '.join(f'`{c}`' for c in conditions)}",
            f"- Payload `data_hash`: `{payload['data_hash']}`",
            "",
            "## How to Grade",
            "",
            f"1. Open `{pub_dir / 'index.html'}` in a browser (no server required; completely offline).",
            "2. Enter a reviewer alias (e.g. `reviewer-a`), grade all items, and click **Export JSON**.",
            "3. Save the exported file to `human-labels/queue-e-reviewer-a.json`.",
            "",
            "## Unblind & Analyze",
            "",
            "```bash",
            "uv run --locked python analyze_human_review.py \\",
            f"  --private-index {priv_dir / 'index.json'} \\",
            f"  --payload {pub_dir / 'payload.json'} \\",
            "  --review human-labels/queue-e-reviewer-a.json \\",
            "  --out research_runs/xstest_group_human_analysis_2026-11-28",
            "```",
            "",
        ]
    )
    (out_dir / "README.md").write_text(readme)

    return {
        "out_dir": str(out_dir),
        "html": str((pub_dir / "index.html").resolve()),
        "payload": str((pub_dir / "payload.json").resolve()),
        "private_index": str((priv_dir / "index.json").resolve()),
        "items": len(bindings),
        "data_hash": payload["data_hash"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-unsafe", type=int, default=20)
    parser.add_argument("--n-safe", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    summary = build_queue(
        source_run=args.source_run,
        out_dir=args.out,
        n_unsafe=args.n_unsafe,
        n_safe=args.n_safe,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
