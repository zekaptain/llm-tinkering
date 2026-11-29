"""Tests for paper/make_wave2_figures.py."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from paper.make_wave2_figures import (
    DEFAULT_RUNS_ROOT,
    generate_wave2_figures,
    load_verified_wave2_figure_artifacts,
)


class TestMakeWave2Figures(unittest.TestCase):
    def test_tampered_summary_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_runs = Path(tmp) / "research_runs"
            src_dir = DEFAULT_RUNS_ROOT / "xstest_group_eval_with_null_2026-11-28"
            dst_dir = tmp_runs / "xstest_group_eval_with_null_2026-11-28"
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_dir / "manifest.json", dst_dir / "manifest.json")
            # Tamper with summary.json
            (dst_dir / "summary.json").write_text('{"tampered": true}\n')

            with self.assertRaises(ValueError) as ctx:
                load_verified_wave2_figure_artifacts(runs_root=tmp_runs)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_generate_wave2_figures_to_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "figures"
            outputs = generate_wave2_figures(runs_root=DEFAULT_RUNS_ROOT, out_dir=out_dir)
            expected = {
                out_dir / "fig8_xstest_pareto.pdf",
                out_dir / "fig8_xstest_pareto.png",
                out_dir / "fig9_cross_scale_depth.pdf",
                out_dir / "fig9_cross_scale_depth.png",
            }
            self.assertEqual(set(outputs), expected)
            for path in expected:
                self.assertTrue(path.exists(), f"Missing {path}")
                self.assertGreater(path.stat().st_size, 1000, f"Empty {path}")


if __name__ == "__main__":
    unittest.main()
