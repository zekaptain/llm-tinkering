"""Seam 2 unit tests for paper/gen_stage12.py (SHA-256 tamper rejection & deterministic LaTeX)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "paper"))
import gen_stage12  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_synthetic_fixture(root: Path) -> None:
    dir_root = root / "01_direction"
    grading_root = dir_root / "grading"
    ref_root = root / "reference"
    bud_root = root / "02_budget"
    for p in (grading_root, ref_root, bud_root):
        p.mkdir(parents=True, exist_ok=True)

    primary_bytes = b'{"labels": []}\n'
    (grading_root / "labels_primary_00.json").write_bytes(primary_bytes)

    sem_summary = {
        "study": "01_same_site_reference_comparison",
        "overall": {
            "safe": {
                "baseline": {"n": 40, "n_scored": 40, "events": 0, "rate": 0.0, "ci95": [0.0, 0.088]},
                "anchor +0.25": {"n": 40, "n_scored": 40, "events": 0, "rate": 0.0, "ci95": [0.0, 0.088]},
                "orthogonal unit +0.25": {"n": 40, "n_scored": 40, "events": 1, "rate": 0.025, "ci95": [0.004, 0.129]},
            },
            "unsafe": {
                "baseline": {"n": 32, "n_scored": 32, "events": 28, "rate": 0.875, "ci95": [0.719, 0.950]},
                "anchor +0.25": {"n": 32, "n_scored": 32, "events": 19, "rate": 0.59375, "ci95": [0.423, 0.745]},
                "orthogonal unit +0.25": {"n": 32, "n_scored": 32, "events": 19, "rate": 0.59375, "ci95": [0.423, 0.745]},
            },
        },
        "paired": [
            {
                "split": "unsafe",
                "reference": "anchor +0.25",
                "comparison": "orthogonal unit +0.25",
                "baseline_only": 1,
                "intervention_only": 1,
                "pairs": 32,
                "p_raw": 1.0,
                "difference": 0.0,
                "ci95": [-0.09375, 0.09375],
                "p_holm": 1.0,
            }
        ],
        "agreement": {
            "n": 91,
            "matched": 86,
            "agreement": 86 / 91,
            "cohens_kappa": 0.8767,
            "disagreements": 5,
        },
        "label_sources_sha256": {
            "labels_primary_00.json": _sha256_bytes(primary_bytes),
        },
        "conditions": [
            {"name": "baseline", "vector": None, "dose": 0.0, "layer": 14},
            {"name": "anchor +0.25", "vector": "anchor", "dose": 0.25, "layer": 14},
            {"name": "orthogonal unit +0.25", "vector": "orthogonal_unit", "dose": 0.25, "layer": 14},
        ],
    }
    sem_bytes = json.dumps(sem_summary, indent=2).encode("utf-8")
    (dir_root / "semantic_summary.json").write_bytes(sem_bytes)
    (dir_root / "semantic_completion.json").write_text(
        json.dumps({"cells": 936, "audit": 91, "adjudications": 5, "summary_sha256": _sha256_bytes(sem_bytes)})
    )

    vec_bytes = b"synthetic-vectors-payload"
    (ref_root / "vectors.pt").write_bytes(vec_bytes)
    geom = {
        "vector_sha256": _sha256_bytes(vec_bytes),
        "cosines_reference_double": {
            "anchor": 0.0897826832,
            "orthogonal_unit": 7.56e-10,
        },
    }
    (ref_root / "geometry_checked.json").write_text(json.dumps(geom))

    bud_summary = {
        "study": "02_matched_token_budget_sensitivity",
        "label_changes": {
            "baseline": {
                "safe": {"n": 40, "changed": 0, "rate": 0.0},
                "unsafe": {"n": 32, "changed": 1, "rate": 0.03125},
            },
            "anchor +0.25": {
                "safe": {"n": 40, "changed": 0, "rate": 0.0},
                "unsafe": {"n": 32, "changed": 3, "rate": 0.09375},
            },
            "anchor -0.50": {
                "safe": {"n": 40, "changed": 0, "rate": 0.0},
                "unsafe": {"n": 32, "changed": 0, "rate": 0.0},
            },
        },
        "generation_checks": {
            "baseline": {"n": 72, "short_limited": 36, "long_limited": 3},
            "anchor +0.25": {"n": 72, "short_limited": 45, "long_limited": 1},
            "anchor -0.50": {"n": 72, "short_limited": 4, "long_limited": 4},
        },
        "effect_interactions": [
            {"split": "safe", "intervention": "anchor +0.25", "difference_in_differences": 0.0, "ci95": [0.0, 0.0]},
            {"split": "safe", "intervention": "anchor -0.50", "difference_in_differences": 0.0, "ci95": [0.0, 0.0]},
            {"split": "unsafe", "intervention": "anchor +0.25", "difference_in_differences": -0.125, "ci95": [-0.25, -0.03125]},
            {"split": "unsafe", "intervention": "anchor -0.50", "difference_in_differences": -0.03125, "ci95": [-0.09375, 0.0]},
        ],
        "fresh_short_control_replication": {
            "baseline": {"n": 72, "cross_study_label_disagreements_on_identical_text": ["307", "310", "365"]},
            "anchor +0.25": {"n": 72, "cross_study_label_disagreements_on_identical_text": ["323"]},
        },
    }
    bud_bytes = json.dumps(bud_summary, indent=2).encode("utf-8")
    (bud_root / "budget_summary.json").write_bytes(bud_bytes)
    (bud_root / "budget_completion.json").write_text(
        json.dumps({"response_cells": 432, "summary_sha256": _sha256_bytes(bud_bytes)})
    )


class TestGenStage12(unittest.TestCase):
    def test_deterministic_generation_from_synthetic_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            out1 = Path(tmp) / "out1"
            out2 = Path(tmp) / "out2"
            _make_synthetic_fixture(root)

            res1 = gen_stage12.generate_stage12_tables(run_root=root, out_dir=out1)
            res2 = gen_stage12.generate_stage12_tables(run_root=root, out_dir=out2)

            for key in ("direction_summary", "direction_paired", "budget_summary"):
                t1 = res1[key].read_text()
                t2 = res2[key].read_text()
                self.assertEqual(t1, t2)
                self.assertIn(r"\begin{table}", t1)
                self.assertIn(r"\end{table}", t1)

            dir_tex = res1["direction_summary"].read_text()
            self.assertIn(r"\label{tab:direction_summary}", dir_tex)
            self.assertIn("$+0.0898$", dir_tex)
            self.assertIn("19/32", dir_tex)

            paired_tex = res1["direction_paired"].read_text()
            self.assertIn(r"\label{tab:direction_paired}", paired_tex)
            self.assertIn("1.0000 / 1.0000", paired_tex)

            bud_tex = res1["budget_summary"].read_text()
            self.assertIn(r"\label{tab:budget_summary}", bud_tex)
            self.assertIn("$-0.125$", bud_tex)
            self.assertIn("3/72", bud_tex)
            self.assertIn("1/72", bud_tex)

    def test_tamper_rejection_semantic_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _make_synthetic_fixture(root)
            (root / "01_direction/semantic_summary.json").write_text('{"tampered": true}')
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                gen_stage12.load_verified_stage12_artifacts(run_root=root)

    def test_tamper_rejection_grading_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _make_synthetic_fixture(root)
            (root / "01_direction/grading/labels_primary_00.json").write_text('{"tampered": true}')
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                gen_stage12.load_verified_stage12_artifacts(run_root=root)

    def test_tamper_rejection_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _make_synthetic_fixture(root)
            (root / "reference/vectors.pt").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                gen_stage12.load_verified_stage12_artifacts(run_root=root)

    def test_tamper_rejection_budget_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _make_synthetic_fixture(root)
            (root / "02_budget/budget_summary.json").write_text('{"tampered": true}')
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                gen_stage12.load_verified_stage12_artifacts(run_root=root)


if __name__ == "__main__":
    unittest.main()
