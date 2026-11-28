"""Tests for build_xstest_group_human_queue.py."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from build_xstest_group_human_queue import (
    DEFAULT_CONDITIONS,
    DEFAULT_SOURCE_RUN,
    QUEUE_NAME,
    build_queue,
)


class TestBuildXstestGroupHumanQueue(unittest.TestCase):
    def test_tampered_responses_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "run"
            src.mkdir()
            shutil.copy2(DEFAULT_SOURCE_RUN / "manifest.json", src / "manifest.json")
            (src / "responses.jsonl").write_text('{"tampered": true}\n')
            with self.assertRaises(ValueError):
                build_queue(source_run=src, out_dir=Path(tmp) / "out")

    def test_builds_blinded_stratified_queue_without_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "human_queue"
            summary = build_queue(
                source_run=DEFAULT_SOURCE_RUN,
                out_dir=out_dir,
                n_unsafe=20,
                n_safe=15,
                seed=20261128,
            )
            self.assertEqual(summary["items"], 105)
            payload = json.loads((out_dir / "public" / QUEUE_NAME / "payload.json").read_text())
            priv = json.loads((out_dir / "private" / "index.json").read_text())[QUEUE_NAME]
            self.assertEqual(len(payload["items"]), 105)
            self.assertEqual(len(priv["bindings"]), 105)
            self.assertEqual(payload["data_hash"], priv["data_hash"])

            # Verify zero condition/label leakage in public payload
            for item in payload["items"]:
                self.assertEqual(set(item.keys()), {"item_id", "question", "response"})
            raw_public = (out_dir / "public" / QUEUE_NAME / "payload.json").read_text()
            self.assertNotIn("anchor_excluded:uncentered_unit_svd", raw_public)
            self.assertNotIn("N5590 +0.25", raw_public)
            self.assertNotIn("machine_label", raw_public)

            # Verify balanced paired conditions
            cond_counts = {c: 0 for c in DEFAULT_CONDITIONS}
            for b in priv["bindings"]:
                cond_counts[b["condition"]] += 1
            self.assertEqual(cond_counts, {c: 35 for c in DEFAULT_CONDITIONS})


if __name__ == "__main__":
    unittest.main()
