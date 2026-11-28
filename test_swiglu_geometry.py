"""Seam 1 regression tests for SwiGLU weight geometry diagnostics, without model downloads."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import swiglu_geometry as sg


def _make_mlp(gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor) -> SimpleNamespace:
    """Create a synthetic SwiGLU MLP namespace holding gate_proj, up_proj, and down_proj."""
    n_units, hidden = gate_w.shape
    gate = torch.nn.Linear(hidden, n_units, bias=False)
    up = torch.nn.Linear(hidden, n_units, bias=False)
    down = torch.nn.Linear(n_units, hidden, bias=False)
    with torch.no_grad():
        gate.weight.copy_(gate_w)
        up.weight.copy_(up_w)
        down.weight.copy_(down_w)
    return SimpleNamespace(gate_proj=gate, up_proj=up, down_proj=down)


class TinySwiGLUModel(torch.nn.Module):
    """Minimal multi-layer SwiGLU model matching Qwen3 attribute layout."""

    def __init__(self, n_layers: int = 4, hidden_size: int = 6, intermediate_size: int = 10, seed: int = 1234):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        layers = []
        for _ in range(n_layers):
            gate_w = torch.randn(intermediate_size, hidden_size, generator=gen, dtype=torch.float32).to(torch.bfloat16)
            up_w = torch.randn(intermediate_size, hidden_size, generator=gen, dtype=torch.float32).to(torch.bfloat16)
            down_w = torch.randn(hidden_size, intermediate_size, generator=gen, dtype=torch.float32).to(torch.bfloat16)
            gate = torch.nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
            up = torch.nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
            down = torch.nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                gate.weight.copy_(gate_w)
                up.weight.copy_(up_w)
                down.weight.copy_(down_w)
            layers.append(SimpleNamespace(mlp=SimpleNamespace(gate_proj=gate, up_proj=up, down_proj=down)))
        self.model = SimpleNamespace(layers=layers)


class ExtractSwiGLUMetricsTests(unittest.TestCase):
    def test_exact_norms_cosines_and_midrank_percentiles(self):
        # 4 neurons, hidden_size = 4
        gate_w = torch.tensor(
            [
                [3.0, 4.0, 0.0, 0.0],  # norm 5
                [1.0, 0.0, 0.0, 0.0],  # norm 1
                [0.0, 2.0, 0.0, 0.0],  # norm 2
                [0.0, 0.0, 3.0, 4.0],  # norm 5 (ties with N0)
            ],
            dtype=torch.float64,
        )
        up_w = torch.tensor(
            [
                [6.0, 8.0, 0.0, 0.0],   # norm 10, cos(gate, up) = +1.0
                [-2.0, 0.0, 0.0, 0.0],  # norm 2,  cos(gate, up) = -1.0
                [0.0, 0.0, 3.0, 0.0],   # norm 3,  cos(gate, up) = 0.0
                [0.0, 0.0, 3.0, -4.0],  # norm 5,  cos(gate, up) = (9 - 16) / 25 = -0.28
            ],
            dtype=torch.float64,
        )
        # down_proj has shape [hidden_size, n_units], so column n is down_w[:, n].
        down_w = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0],
                [5.0, 0.0, 4.0, 0.0],
                [12.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        # Column norms: N0=13, N1=1, N2=5, N3=0
        mlp = _make_mlp(gate_w.float(), up_w.float(), down_w.float())
        res = sg.extract_swiglu_metrics(mlp, [0, 1, 2, 3])

        self.assertEqual(res["n_units"], 4)
        self.assertEqual(res["hidden_size"], 4)

        n0 = res["neurons"][0]
        self.assertAlmostEqual(n0["gate_norm"], 5.0, places=6)
        self.assertAlmostEqual(n0["up_norm"], 10.0, places=6)
        self.assertAlmostEqual(n0["down_norm"], 13.0, places=6)
        self.assertAlmostEqual(n0["gate_up_cosine"], 1.0, places=6)
        self.assertAlmostEqual(n0["gate_to_up_norm_ratio"], 0.5, places=6)
        # gate_norms = [5, 1, 2, 5]: for 5 -> 2 strictly less + 2 equal -> (2 + 0.5*2)/4 * 100 = 75.0
        self.assertAlmostEqual(n0["gate_norm_percentile"], 75.0, places=10)
        # up_norms = [10, 2, 3, 5]: for 10 -> (3 + 0.5)/4 * 100 = 87.5
        self.assertAlmostEqual(n0["up_norm_percentile"], 87.5, places=10)
        # down_norms = [13, 1, 5, 0]: for 13 -> (3 + 0.5)/4 * 100 = 87.5
        self.assertAlmostEqual(n0["down_norm_percentile"], 87.5, places=10)

        n1 = res["neurons"][1]
        self.assertAlmostEqual(n1["gate_norm"], 1.0, places=6)
        self.assertAlmostEqual(n1["up_norm"], 2.0, places=6)
        self.assertAlmostEqual(n1["down_norm"], 1.0, places=6)
        self.assertAlmostEqual(n1["gate_up_cosine"], -1.0, places=6)
        self.assertAlmostEqual(n1["gate_norm_percentile"], 12.5, places=10)

        n2 = res["neurons"][2]
        self.assertAlmostEqual(n2["gate_norm"], 2.0, places=6)
        self.assertAlmostEqual(n2["up_norm"], 3.0, places=6)
        self.assertAlmostEqual(n2["down_norm"], 5.0, places=6)
        self.assertAlmostEqual(n2["gate_up_cosine"], 0.0, places=6)
        self.assertAlmostEqual(n2["gate_norm_percentile"], 37.5, places=10)

        n3 = res["neurons"][3]
        self.assertAlmostEqual(n3["gate_norm"], 5.0, places=6)
        self.assertAlmostEqual(n3["up_norm"], 5.0, places=6)
        self.assertAlmostEqual(n3["down_norm"], 0.0, places=6)
        self.assertAlmostEqual(n3["gate_up_cosine"], -0.28, places=6)
        self.assertAlmostEqual(n3["gate_norm_percentile"], 75.0, places=10)
        self.assertAlmostEqual(n3["down_norm_percentile"], 12.5, places=10)

    def test_zero_gate_and_up_vectors_produce_finite_metrics(self):
        gate_w = torch.zeros((3, 4), dtype=torch.bfloat16)
        up_w = torch.zeros((3, 4), dtype=torch.bfloat16)
        down_w = torch.ones((4, 3), dtype=torch.bfloat16)
        gate_w[1, 0] = 2.0
        up_w[1, 0] = 2.0
        mlp = SimpleNamespace(
            gate_proj=SimpleNamespace(weight=gate_w),
            up_proj=SimpleNamespace(weight=up_w),
            down_proj=SimpleNamespace(weight=down_w),
        )
        res = sg.extract_swiglu_metrics(mlp, [0, 1])
        self.assertEqual(res["neurons"][0]["gate_norm"], 0.0)
        self.assertEqual(res["neurons"][0]["up_norm"], 0.0)
        self.assertEqual(res["neurons"][0]["gate_up_cosine"], 0.0)
        self.assertIsNone(res["neurons"][0]["gate_to_up_norm_ratio"])
        self.assertAlmostEqual(res["neurons"][1]["gate_up_cosine"], 1.0, places=6)
        json.dumps(res, allow_nan=False)

    def test_invalid_shapes_and_bounds_raise(self):
        mlp = _make_mlp(torch.ones((3, 4)), torch.ones((3, 4)), torch.ones((4, 3)))
        with self.assertRaises(ValueError):
            sg.extract_swiglu_metrics(mlp, [3])
        with self.assertRaises(ValueError):
            sg.extract_swiglu_metrics(mlp, [-1])
        bad_mlp = SimpleNamespace(
            gate_proj=SimpleNamespace(weight=torch.ones((3, 4))),
            up_proj=SimpleNamespace(weight=torch.ones((3, 5))),
            down_proj=SimpleNamespace(weight=torch.ones((4, 3))),
        )
        with self.assertRaises(ValueError):
            sg.extract_swiglu_metrics(bad_mlp, [0])


class CalibratedNeighborsTests(unittest.TestCase):
    def _build_planted_matrix(self) -> torch.Tensor:
        # 20 units, hidden=8; planted positive, antipodal, and partner alignments for query 0.
        gen = torch.Generator().manual_seed(99)
        mat = torch.randn((20, 8), generator=gen, dtype=torch.float64)
        # Keep background units 6..19 weakly aligned with e_0 by zeroing dim 0 and scaling small.
        mat[6:, 0] = 0.05 * torch.randn((14,), generator=gen, dtype=torch.float64)
        mat[6:, 1:] = torch.randn((14, 7), generator=gen, dtype=torch.float64)

        mat[0] = torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        mat[1] = torch.tensor([3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # cos = +1.0
        mat[2] = torch.tensor([math.sqrt(3.0) / 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # +0.8660
        mat[3] = torch.tensor([-2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # cos = -1.0
        mat[4] = torch.tensor([-0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # cos = -0.8
        mat[5] = torch.tensor([0.5, math.sqrt(0.75), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # cos = +0.5
        return mat

    def test_positive_antipodal_recovery_and_named_partners(self):
        mat = self._build_planted_matrix()
        res = sg.calibrated_neighbors(
            mat,
            query_ids=[0],
            k=5,
            null_pairs=2000,
            seed=20261127,
            partner_ids={0: [5, 3]},
        )

        q0 = res["queries"][0]
        self.assertEqual(res["k"], 5)
        self.assertAlmostEqual(q0["self_norm"], 2.0, places=12)

        pos = q0["positive_neighbors"]
        neg = q0["negative_neighbors"]
        self.assertEqual(len(pos), 5)
        self.assertEqual(len(neg), 5)

        # Self is strictly excluded from both lists.
        self.assertNotIn(0, [nb["neuron"] for nb in pos])
        self.assertNotIn(0, [nb["neuron"] for nb in neg])

        # Exact planted positive ordering.
        self.assertEqual(pos[0]["neuron"], 1)
        self.assertAlmostEqual(pos[0]["cosine"], 1.0, places=12)
        self.assertEqual(pos[1]["neuron"], 2)
        self.assertAlmostEqual(pos[1]["cosine"], math.sqrt(3.0) / 2.0, places=12)

        # Exact planted antipodal ordering.
        self.assertEqual(neg[0]["neuron"], 3)
        self.assertAlmostEqual(neg[0]["cosine"], -1.0, places=12)
        self.assertEqual(neg[1]["neuron"], 4)
        self.assertAlmostEqual(neg[1]["cosine"], -0.8, places=12)

        # Exact z-score formula and percentile bounds against empirical null.
        null_mean = res["null"]["mean"]
        null_std = res["null"]["std"]
        self.assertGreater(null_std, 0.0)
        for nb in pos + neg:
            expected_z = (nb["cosine"] - null_mean) / null_std
            self.assertAlmostEqual(nb["z_score"], expected_z, places=12)
            self.assertGreaterEqual(nb["empirical_percentile"], 0.0)
            self.assertLessEqual(nb["empirical_percentile"], 100.0)
            self.assertGreaterEqual(nb["empirical_tail_percentile"], 0.0)
            self.assertLessEqual(nb["empirical_tail_percentile"], 100.0)

        self.assertGreater(pos[0]["z_score"], 2.0)
        self.assertLess(neg[0]["z_score"], -2.0)
        self.assertGreater(pos[0]["empirical_percentile"], 95.0)
        self.assertLess(neg[0]["empirical_percentile"], 5.0)
        self.assertLess(pos[0]["empirical_tail_percentile"], 5.0)
        self.assertLess(neg[0]["empirical_tail_percentile"], 5.0)

        # Named partner explicit lookup.
        partners = q0["named_partners"]
        self.assertEqual(set(partners.keys()), {5, 3})
        self.assertAlmostEqual(partners[5]["cosine"], 0.5, places=12)
        self.assertAlmostEqual(partners[3]["cosine"], -1.0, places=12)
        self.assertEqual(partners[3]["negative_rank"], 1)
        self.assertEqual(partners[3]["positive_rank"], 19)
        self.assertAlmostEqual(
            partners[5]["z_score"], (0.5 - null_mean) / null_std, places=12
        )

    def test_determinism_and_transpose_equivalence(self):
        mat = self._build_planted_matrix()
        r1 = sg.calibrated_neighbors(mat, [0, 2], k=4, null_pairs=500, seed=77, partner_ids=[3, 5])
        r2 = sg.calibrated_neighbors(mat, [0, 2], k=4, null_pairs=500, seed=77, partner_ids=[3, 5])
        r_t = sg.calibrated_neighbors(mat.T, [0, 2], k=4, null_pairs=500, seed=77, partner_ids=[3, 5], transpose=True)
        self.assertEqual(r1, r2)
        self.assertEqual(r1, r_t)

        # Different seed keeps exact neighbor cosines identical while varying null sample.
        r_other = sg.calibrated_neighbors(mat, [0, 2], k=4, null_pairs=500, seed=78, partner_ids=[3, 5])
        self.assertEqual(
            [x["neuron"] for x in r1["queries"][0]["positive_neighbors"]],
            [x["neuron"] for x in r_other["queries"][0]["positive_neighbors"]],
        )
        self.assertNotEqual(r1["null"]["mean"], r_other["null"]["mean"])

    def test_null_strictly_excludes_self_pairs(self):
        # On the identity matrix, every non-self pair has cosine exactly 0.0, while self-pairs have 1.0.
        eye = torch.eye(6, dtype=torch.float64)
        res = sg.calibrated_neighbors(eye, [0], k=3, null_pairs=1000, seed=42)
        self.assertEqual(res["null"]["mean"], 0.0)
        self.assertEqual(res["null"]["std"], 0.0)
        self.assertEqual(res["null"]["min"], 0.0)
        self.assertEqual(res["null"]["max"], 0.0)
        self.assertEqual(res["queries"][0]["positive_neighbors"][0]["z_score"], 0.0)
        json.dumps(res, allow_nan=False)

    def test_k_clamps_to_n_units_minus_one(self):
        mat = torch.eye(4, dtype=torch.float64)
        res = sg.calibrated_neighbors(mat, [1], k=50, null_pairs=100, seed=1)
        self.assertEqual(res["k"], 3)
        self.assertEqual(len(res["queries"][1]["positive_neighbors"]), 3)
        self.assertNotIn(1, [x["neuron"] for x in res["queries"][1]["positive_neighbors"]])


class CrossLayerAlignmentTests(unittest.TestCase):
    def _build_layers(self) -> list[torch.Tensor]:
        # 4 layers, hidden_size = 4, n_units = 6 per layer; shape [hidden, n_units]
        l0 = torch.tensor(
            [
                [0.0, 0.6, -5.0, 0.1, 0.0, 0.0],
                [1.0, 0.8, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        l1 = torch.tensor(
            [
                [2.0, 0.0, 0.0, 0.8, -0.6, 0.0],  # N0 is query [2, 0, 0, 0]
                [0.0, 1.0, 0.0, 0.6, 0.8, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        l2 = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, -0.2, 3.0],  # N5 is exact positive match (norm 3)
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            ],
            dtype=torch.float64,
        )
        l3 = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # All orthogonal to e_0
                [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        return [l0, l1, l2, l3]

    def test_cross_layer_alignment_recovers_exact_signed_and_antipodal_hits(self):
        layers = self._build_layers()
        res = sg.cross_layer_alignment(layers, query_layer=1, query_neuron=0, top_k=2)

        self.assertEqual(res["query_layer"], 1)
        self.assertEqual(res["query_neuron"], 0)
        self.assertAlmostEqual(res["query_norm"], 2.0, places=12)
        self.assertEqual(res["n_layers"], 4)
        self.assertEqual(sorted(res["layers"].keys()), [0, 1, 2, 3])

        # Layer 0: exact antipodal N2 (-1.0, norm 5) and positive N1 (+0.6, norm 1).
        self.assertFalse(res["layers"][0]["excluded_self"])
        self.assertEqual(res["layers"][0]["top_negative"][0]["neuron"], 2)
        self.assertAlmostEqual(res["layers"][0]["top_negative"][0]["cosine"], -1.0, places=12)
        self.assertAlmostEqual(res["layers"][0]["top_negative"][0]["column_norm"], 5.0, places=12)
        self.assertEqual(res["layers"][0]["top_positive"][0]["neuron"], 1)
        self.assertAlmostEqual(res["layers"][0]["top_positive"][0]["cosine"], 0.6, places=12)

        # Layer 1 (same layer): self N0 excluded; top positive N3 (+0.8), top negative N4 (-0.6).
        self.assertTrue(res["layers"][1]["excluded_self"])
        self.assertNotIn(0, [x["neuron"] for x in res["layers"][1]["top_positive"]])
        self.assertNotIn(0, [x["neuron"] for x in res["layers"][1]["top_negative"]])
        self.assertEqual(res["layers"][1]["top_positive"][0]["neuron"], 3)
        self.assertAlmostEqual(res["layers"][1]["top_positive"][0]["cosine"], 0.8, places=12)
        self.assertEqual(res["layers"][1]["top_negative"][0]["neuron"], 4)
        self.assertAlmostEqual(res["layers"][1]["top_negative"][0]["cosine"], -0.6, places=12)

        # Layer 2: exact positive match N5 (+1.0, norm 3).
        self.assertEqual(res["layers"][2]["top_positive"][0]["neuron"], 5)
        self.assertAlmostEqual(res["layers"][2]["top_positive"][0]["cosine"], 1.0, places=12)
        self.assertAlmostEqual(res["layers"][2]["top_positive"][0]["column_norm"], 3.0, places=12)

        # Layer 3: all orthogonal.
        self.assertAlmostEqual(res["layers"][3]["max_abs_cosine"], 0.0, places=12)

        # Best other-layer summaries.
        self.assertEqual(res["best_other_layer_positive"]["layer"], 2)
        self.assertEqual(res["best_other_layer_positive"]["neuron"], 5)
        self.assertAlmostEqual(res["best_other_layer_positive"]["cosine"], 1.0, places=12)
        self.assertEqual(res["best_other_layer_negative"]["layer"], 0)
        self.assertEqual(res["best_other_layer_negative"]["neuron"], 2)
        self.assertAlmostEqual(res["best_other_layer_negative"]["cosine"], -1.0, places=12)

    def test_cross_layer_alignment_many_matches_single_and_accepts_linear_modules(self):
        raw_layers = self._build_layers()
        module_layers = []
        for w in raw_layers:
            lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.float64)
            with torch.no_grad():
                lin.weight.copy_(w)
            module_layers.append(lin)

        queries = [(1, 0), (0, 2), (2, 5)]
        batched = sg.cross_layer_alignment_many(module_layers, queries, top_k=3)
        for q_layer, q_neuron in queries:
            single = sg.cross_layer_alignment(raw_layers, q_layer, q_neuron, top_k=3)
            self.assertEqual(batched[(q_layer, q_neuron)], single)


class SyntheticPipelineTests(unittest.TestCase):
    def test_end_to_end_synthetic_model_analysis_and_report(self):
        model = TinySwiGLUModel(n_layers=4, hidden_size=6, intermediate_size=10, seed=2026)
        studied = {1: [0, 3], 2: [4]}
        named_partners = {(1, 0): [5, 7]}
        panel_entries = [
            {"layer": 1, "neuron": 2, "stratum": "high", "legacy_contrast": 1.4, "pooled_d": 1.35, "column_norm": 1.1},
            {"layer": 1, "neuron": 6, "stratum": "random", "legacy_contrast": -0.1, "pooled_d": -0.09, "column_norm": 1.0},
        ]

        summary = sg.analyze_swiglu_geometry(
            model,
            studied,
            panel_entries,
            named_partners,
            k=4,
            null_pairs=200,
            seed=20261127,
            cross_layer_top_k=2,
            model_name="synthetic/tiny-swiglu",
            revision="test-rev",
        )

        # Strict JSON serialization with no NaN/Inf.
        serialized = json.dumps(summary, indent=2, allow_nan=False)
        parsed = json.loads(serialized)

        self.assertEqual(parsed["config"]["n_layers"], 4)
        self.assertEqual(parsed["config"]["panel_layer"], 1)
        self.assertEqual(parsed["config"]["panel_count"], 2)
        self.assertIn("5", parsed["calibrated_neighbors"]["1"]["down_proj"]["queries"]["0"]["named_partners"])
        self.assertIn("7", parsed["calibrated_neighbors"]["1"]["gate_proj"]["queries"]["0"]["named_partners"])
        self.assertIn("L1_N0", parsed["cross_layer_alignment"])
        self.assertIn("L1_N2", parsed["cross_layer_alignment"])
        self.assertIn("L2_N4", parsed["cross_layer_alignment"])
        self.assertEqual(len(parsed["cross_layer_alignment"]["L1_N0"]["layers"]), 4)

        report = sg.render_report(parsed)
        self.assertIn("L1 N0", report)
        self.assertIn("N5", report)
        self.assertIn("L1_N2", report)

    def test_existing_output_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            existing = Path(tmpdir) / "already_exists"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                sg.main(["--out", str(existing)])


if __name__ == "__main__":
    unittest.main()
