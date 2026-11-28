"""Seam 2 tests for paper/gen_wave2.py."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from paper.gen_wave2 import (
    DEFAULT_RUNS_ROOT,
    RUN_SPECS,
    generate_all,
    load_verified_wave2_artifacts,
    verify_sha256,
)


class TestGenWave2(unittest.TestCase):
    def test_verify_sha256_rejects_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "artifact.json"
            p.write_text('{"ok": true}\n')
            with self.assertRaises(ValueError):
                verify_sha256(p, "0" * 64, "tampered")

    def test_load_verified_rejects_tampered_summary(self) -> None:
        for idx in range(len(RUN_SPECS)):
            with self.subTest(run=RUN_SPECS[idx][0]):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_root = Path(tmp)
                    for _, run_dir_name, summary_name, _ in RUN_SPECS:
                        src_dir = DEFAULT_RUNS_ROOT / run_dir_name
                        dst_dir = tmp_root / run_dir_name
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_dir / "manifest.json", dst_dir / "manifest.json")
                        shutil.copy2(src_dir / summary_name, dst_dir / summary_name)

                    tampered_summary = tmp_root / RUN_SPECS[idx][1] / RUN_SPECS[idx][2]
                    tampered_summary.write_text(tampered_summary.read_text() + "\n")

                    with self.assertRaises(ValueError):
                        load_verified_wave2_artifacts(tmp_root)

    def test_deterministic_table_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            out1 = generate_all(DEFAULT_RUNS_ROOT, Path(tmp1))
            out2 = generate_all(DEFAULT_RUNS_ROOT, Path(tmp2))
            self.assertEqual([p.name for p in out1], [p.name for p in out2])
            for p1, p2 in zip(out1, out2):
                self.assertEqual(p1.read_text(), p2.read_text())
                text = p1.read_text()
                self.assertIn(r"\begin{table}", text)
                self.assertIn(r"\end{table}", text)


if __name__ == "__main__":
    unittest.main()
