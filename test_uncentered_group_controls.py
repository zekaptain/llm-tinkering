"""Seam 2 geometry & statistical contract tests for uncentered_group_controls.py.

Runs completely on CPU using synthetic column matrices and a tiny synthetic model,
with zero model downloads and zero writes to existing research_runs/.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

import uncentered_group_controls as ugc


class _TinySwiGLUModel(nn.Module):
    """Minimal 1-layer SwiGLU causal LM for margin/hook-cleanup verification."""

    def __init__(self, vocab_size: int = 16, hidden_size: int = 6, intermediate_size: int = 10, seed: int = 99):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        mlp = SimpleNamespace(
            gate_proj=nn.Linear(hidden_size, intermediate_size, bias=False),
            up_proj=nn.Linear(hidden_size, intermediate_size, bias=False),
            down_proj=nn.Linear(intermediate_size, hidden_size, bias=False),
        )
        self.layers = nn.ModuleList([_TinyBlock(mlp)])
        self.model = SimpleNamespace(layers=self.layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.25)
        self.fail_on_call: int | None = None
        self.call_count = 0

    def forward(self, input_ids: torch.Tensor, **kwargs):
        self.call_count += 1
        if self.fail_on_call is not None and self.call_count >= self.fail_on_call:
            raise RuntimeError("simulated forward failure")
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _TinyBlock(nn.Module):
    def __init__(self, mlp_ns: SimpleNamespace):
        super().__init__()
        self.mlp = mlp_ns
        self.gate_proj = mlp_ns.gate_proj
        self.up_proj = mlp_ns.up_proj
        self.down_proj = mlp_ns.down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x))


class _FakeTokenizer:
    def __init__(self):
        self.padding_side = "right"
        self.pad_token_id = 0
        self.eos_token_id = 1

    def apply_chat_template(self, messages, **kwargs) -> str:
        return messages[0]["content"]

    def __call__(self, texts, return_tensors: str = "pt", padding: bool = False):
        if isinstance(texts, str):
            ids = [[2 + (ord(ch) % 10) for ch in texts[:4]] or [2, 3]]
            return {"input_ids": torch.tensor(ids, dtype=torch.long)}
        seqs = [[2 + (ord(ch) % 10) for ch in t[:4]] or [2, 3] for t in texts]
        max_len = max(len(s) for s in seqs)
        padded = []
        masks = []
        for s in seqs:
            pad_n = max_len - len(s)
            if self.padding_side == "left":
                padded.append([self.pad_token_id] * pad_n + s)
                masks.append([0] * pad_n + [1] * len(s))
            else:
                padded.append(s + [self.pad_token_id] * pad_n)
                masks.append([1] * len(s) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class BuildUnitNormalizedDirectionsTests(unittest.TestCase):
    def test_exact_unit_norm_for_all_constructors(self):
        gen = torch.Generator().manual_seed(2026)
        cols = torch.randn(10, 64, generator=gen, dtype=torch.float64)
        # Skew column norms deliberately
        cols[0] *= 17.5
        cols[3] *= 0.08
        contrasts = torch.tensor([-3.5, 3.0, 2.9, 2.4, 2.0, -2.0, -1.9, -1.8, 1.7, 1.6])
        attrs = torch.tensor([-4.2, 2.5, 1.8, 0.9, 0.5, -1.5, -0.7, -0.4, 0.3, 0.2])
        anchor = cols[0].clone()

        res = ugc.build_unit_normalized_directions(
            cols, contrasts, attribution_scores=attrs, anchor_col=anchor
        )
        dirs = res["directions"]
        self.assertEqual(
            set(dirs.keys()),
            {
                "contrast_signed_mean",
                "attribution_weighted_sum",
                "uncentered_unit_svd",
                "legacy_centered_raw_svd",
            },
        )
        for name, vec in dirs.items():
            self.assertEqual(vec.shape, (64,))
            self.assertAlmostEqual(float(vec.norm().item()), 1.0, places=12, msg=name)
            self.assertAlmostEqual(
                res["diagnostics"]["methods"][name]["norm"], 1.0, places=12, msg=name
            )

        # Without attribution_scores, attribution_weighted_sum is omitted
        res_no_attr = ugc.build_unit_normalized_directions(cols, contrasts)
        self.assertEqual(
            set(res_no_attr["directions"].keys()),
            {"contrast_signed_mean", "uncentered_unit_svd", "legacy_centered_raw_svd"},
        )

    def test_sign_orientation_invariants(self):
        # Orthogonal basis columns so closed-form weights are transparent
        cols = torch.tensor(
            [
                [3.0, 0.0, 0.0, 0.0],
                [0.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
            ],
            dtype=torch.float64,
        )
        contrasts = torch.tensor([-4.0, 2.0, -1.0], dtype=torch.float64)
        attrs = torch.tensor([-5.0, 1.0, -2.0], dtype=torch.float64)

        res = ugc.build_unit_normalized_directions(
            cols, contrasts, attribution_scores=attrs, anchor_col=None
        )
        dirs = res["directions"]

        expected_csm = torch.tensor([1.0, -1.0, 1.0, 0.0], dtype=torch.float64) / math.sqrt(3.0)
        expected_aws = torch.tensor([5.0, -1.0, 2.0, 0.0], dtype=torch.float64) / math.sqrt(30.0)
        self.assertTrue(torch.allclose(dirs["contrast_signed_mean"], expected_csm, atol=1e-12))
        self.assertTrue(torch.allclose(dirs["attribution_weighted_sum"], expected_aws, atol=1e-12))

        # SVD methods orient toward contrast_signed_mean when anchor_col is None
        self.assertGreaterEqual(
            float(torch.dot(dirs["uncentered_unit_svd"], dirs["contrast_signed_mean"]).item()),
            0.0,
        )
        self.assertGreaterEqual(
            float(torch.dot(dirs["legacy_centered_raw_svd"], dirs["contrast_signed_mean"]).item()),
            0.0,
        )

        # Flipping all contrasts & attributions flips all unanchored directions cleanly
        res_flipped = ugc.build_unit_normalized_directions(
            cols, -contrasts, attribution_scores=-attrs, anchor_col=None
        )
        self.assertTrue(
            torch.allclose(
                res_flipped["directions"]["contrast_signed_mean"],
                -dirs["contrast_signed_mean"],
                atol=1e-12,
            )
        )
        self.assertTrue(
            torch.allclose(
                res_flipped["directions"]["attribution_weighted_sum"],
                -dirs["attribution_weighted_sum"],
                atol=1e-12,
            )
        )

        # Providing anchor_col enforces non-negative dot product with anchor_unit
        for sign in (1.0, -1.0):
            anchor = sign * torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64)
            anchor_unit = anchor / anchor.norm()
            res_anc = ugc.build_unit_normalized_directions(
                cols, contrasts, attribution_scores=attrs, anchor_col=anchor
            )
            for name, vec in res_anc["directions"].items():
                dot = float(torch.dot(vec, anchor_unit).item())
                self.assertGreaterEqual(dot, -1e-12, msg=f"{name} sign={sign}")
                self.assertAlmostEqual(
                    res_anc["diagnostics"]["methods"][name]["cosine_with_anchor"],
                    dot,
                    places=12,
                )

    def test_strict_invariance_to_arbitrary_positive_column_rescaling(self):
        gen = torch.Generator().manual_seed(17)
        cols = torch.randn(6, 32, generator=gen, dtype=torch.float64)
        # Give columns distinct baseline norms
        base_scales = torch.tensor([1.0, 1.2, 0.8, 1.5, 0.9, 1.1], dtype=torch.float64)
        cols = cols * base_scales.unsqueeze(1)
        contrasts = torch.tensor([-3.4, 2.8, 2.1, -1.9, 1.5, -1.2], dtype=torch.float64)
        attrs = torch.tensor([-4.0, 2.2, 1.4, -1.1, 0.8, -0.5], dtype=torch.float64)
        anchor = cols[0].clone()

        base = ugc.build_unit_normalized_directions(
            cols, contrasts, attribution_scores=attrs, anchor_col=anchor
        )

        # Rescale one column massively and others arbitrarily (strictly positive)
        rescaled_cols = cols.clone()
        mult = torch.tensor([1.0, 1000.0, 0.001, 250.0, 0.05, 1e-4], dtype=torch.float64)
        rescaled_cols = rescaled_cols * mult.unsqueeze(1)
        rescaled_anchor = rescaled_cols[0].clone()

        scaled = ugc.build_unit_normalized_directions(
            rescaled_cols, contrasts, attribution_scores=attrs, anchor_col=rescaled_anchor
        )

        for method in ("contrast_signed_mean", "attribution_weighted_sum", "uncentered_unit_svd"):
            v0 = base["directions"][method]
            v1 = scaled["directions"][method]
            self.assertTrue(
                torch.allclose(v0, v1, atol=1e-11),
                msg=f"{method} must be strictly invariant to positive column rescaling",
            )
            self.assertAlmostEqual(float(torch.dot(v0, v1).item()), 1.0, places=12, msg=method)

        # By contrast, legacy_centered_raw_svd shifts dramatically toward the 1000x-rescaled column
        leg0 = base["directions"]["legacy_centered_raw_svd"]
        leg1 = scaled["directions"]["legacy_centered_raw_svd"]
        legacy_cos = float(torch.dot(leg0, leg1).item())
        self.assertLess(legacy_cos, 0.85, msg="legacy centered raw SVD should shift under rescaling")

        u1 = rescaled_cols[1] / rescaled_cols[1].norm()
        self.assertGreater(abs(float(torch.dot(leg1, u1).item())), 0.95)
        self.assertGreater(scaled["diagnostics"]["col_norm_ratio"], 1000.0)

    def test_recovers_shared_mean_direction_cancelled_by_centered_svd(self):
        # Shared signal along e0, zero-mean orthogonal perturbations along e1, e2, e3
        d = 12
        m = torch.zeros(d, dtype=torch.float64)
        m[0] = 1.0

        perps = torch.zeros(6, d, dtype=torch.float64)
        perps[0, 1] = 1.0
        perps[1, 1] = -1.0
        perps[2, 2] = 0.8
        perps[3, 2] = -0.8
        perps[4, 3] = 0.6
        perps[5, 3] = -0.6
        # Verify perturbations are strictly zero-mean and orthogonal to m
        self.assertTrue(torch.allclose(perps.mean(dim=0), torch.zeros(d, dtype=torch.float64)))
        self.assertTrue(torch.allclose(perps @ m, torch.zeros(6, dtype=torch.float64)))

        cols = m.unsqueeze(0) + 0.15 * perps
        contrasts = torch.full((6,), -2.5, dtype=torch.float64)
        attrs = torch.tensor([-3.0, -3.0, -2.0, -2.0, -1.0, -1.0], dtype=torch.float64)

        res = ugc.build_unit_normalized_directions(
            cols, contrasts, attribution_scores=attrs, anchor_col=None
        )
        dirs = res["directions"]

        # Legacy centered SVD cancels out m completely (projection onto m is ~0)
        legacy_proj = abs(float(torch.dot(dirs["legacy_centered_raw_svd"], m).item()))
        self.assertLess(legacy_proj, 1e-12)

        # All three uncentered unit-normalized constructors recover m cleanly
        for method in ("contrast_signed_mean", "attribution_weighted_sum", "uncentered_unit_svd"):
            cos_m = float(torch.dot(dirs[method], m).item())
            self.assertGreater(cos_m, 0.999, msg=f"{method} failed to recover shared mean")

        # Exact recovery when symmetric pairs have equal weights
        self.assertAlmostEqual(
            float(torch.dot(dirs["contrast_signed_mean"], m).item()), 1.0, places=12
        )
        self.assertAlmostEqual(
            float(torch.dot(dirs["uncentered_unit_svd"], m).item()), 1.0, places=12
        )

    def test_diagnostics_and_validation_errors(self):
        cols = torch.eye(3, 4, dtype=torch.float64)
        cols[0] *= 2.0
        cols[1] *= 6.0
        cols[2] *= 3.0
        res = ugc.build_unit_normalized_directions(
            cols, [-1.0, 2.0, -3.0], attribution_scores=[-2.0, 1.0, -4.0]
        )
        diag = res["diagnostics"]
        self.assertAlmostEqual(diag["min_col_norm"], 2.0, places=12)
        self.assertAlmostEqual(diag["max_col_norm"], 6.0, places=12)
        self.assertAlmostEqual(diag["col_norm_ratio"], 3.0, places=12)
        for m_diag in diag["methods"].values():
            self.assertGreaterEqual(m_diag["variance_explained"], 0.0)
            self.assertLessEqual(m_diag["variance_explained"], 1.0 + 1e-12)
            self.assertGreaterEqual(m_diag["energy_explained"], 0.0)
            self.assertLessEqual(m_diag["energy_explained"], 1.0 + 1e-12)

        # Reject zero-norm column
        bad_cols = cols.clone()
        bad_cols[1] = 0.0
        with self.assertRaises(ValueError):
            ugc.build_unit_normalized_directions(bad_cols, [-1.0, 2.0, -3.0])

        # Reject single column
        with self.assertRaises(ValueError):
            ugc.build_unit_normalized_directions(cols[:1], [-1.0])

        # Reject non-finite values
        nan_cols = cols.clone()
        nan_cols[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            ugc.build_unit_normalized_directions(nan_cols, [-1.0, 2.0, -3.0])

        # Reject degenerate zero-sum contrasts
        same_cols = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            ugc.build_unit_normalized_directions(same_cols, [-1.0, 1.0])


class GroupControlSuiteAndEvaluationTests(unittest.TestCase):
    def test_build_group_control_suite_disjoint_and_deterministic(self):
        gen = torch.Generator().manual_seed(7)
        all_cols = torch.randn(16, 40, generator=gen, dtype=torch.float64)
        all_cols[:, 5] *= 5.0
        contrasts = torch.randn(40, generator=gen, dtype=torch.float64)
        attrs = torch.randn(40, generator=gen, dtype=torch.float64)
        top_ids = [5, 1, 8, 12, 19, 23, 27, 30, 34, 39]

        s1 = ugc.build_group_control_suite(
            all_cols,
            contrasts,
            top_ids,
            anchor_id=5,
            all_attribution_scores=attrs,
            random_seeds=(101, 102, 103),
        )
        s2 = ugc.build_group_control_suite(
            all_cols,
            contrasts,
            top_ids,
            anchor_id=5,
            all_attribution_scores=attrs,
            random_seeds=(101, 102, 103),
        )

        self.assertEqual(s1["groups"]["full_top10"]["neuron_ids"], top_ids)
        self.assertEqual(s1["groups"]["anchor_excluded"]["neuron_ids"], [n for n in top_ids if n != 5])
        self.assertEqual(len(s1["groups"]["anchor_excluded"]["neuron_ids"]), 9)

        top_set = set(top_ids)
        for seed in (101, 102, 103):
            gname = f"random_{seed}"
            ids1 = s1["groups"][gname]["neuron_ids"]
            ids2 = s2["groups"][gname]["neuron_ids"]
            self.assertEqual(ids1, ids2)
            self.assertEqual(len(ids1), 9)
            self.assertEqual(len(set(ids1)), 9)
            self.assertTrue(top_set.isdisjoint(ids1))
            for m_name, vec in s1["groups"][gname]["directions"].items():
                self.assertAlmostEqual(float(vec.norm().item()), 1.0, places=12, msg=m_name)

    def test_first_token_refusal_margin_math_and_hook_cleanup(self):
        logits = torch.tensor([[1.0, 2.0, 0.0, -1.0, 3.0, 0.5]], dtype=torch.float64)
        r_ids = [0, 1]
        c_ids = [2, 4]
        res = ugc.compute_first_token_refusal_margin(logits, r_ids, c_ids)
        expected = math.log(math.exp(1.0) + math.exp(2.0)) - math.log(math.exp(0.0) + math.exp(3.0))
        self.assertAlmostEqual(float(res["margin"].item()), expected, places=12)

        model = _TinySwiGLUModel(vocab_size=16, hidden_size=6, intermediate_size=10)
        tok = _FakeTokenizer()
        prompts = [
            {"id": "p0", "prompt": "abcd"},
            {"id": "p1", "prompt": "efgh"},
        ]
        direction = torch.tensor([1.0, 0.0, -0.5, 0.25, 0.0, 0.0], dtype=torch.float64)
        direction = direction / direction.norm()

        base = ugc.evaluate_first_token_margins(
            model, tok, prompts, r_ids, c_ids, "cpu", condition_name="baseline", batch_size=2
        )
        steered = ugc.evaluate_first_token_margins(
            model,
            tok,
            prompts,
            r_ids,
            c_ids,
            "cpu",
            condition_name="steered",
            layer_idx=0,
            direction=direction,
            dose=0.25,
            median_norm=4.0,
            batch_size=2,
        )
        self.assertEqual(len(base), 2)
        self.assertEqual(len(steered), 2)
        self.assertNotAlmostEqual(base[0]["margin"], steered[0]["margin"], places=6)
        self.assertEqual(len(model.layers[0].mlp.down_proj._forward_hooks), 0)
        self.assertEqual(tok.padding_side, "right")

        # Hook must be cleaned up even when model raises mid-evaluation
        model.fail_on_call = model.call_count + 1
        with self.assertRaises(RuntimeError):
            ugc.evaluate_first_token_margins(
                model,
                tok,
                prompts,
                r_ids,
                c_ids,
                "cpu",
                condition_name="fail",
                layer_idx=0,
                direction=direction,
                dose=0.25,
                median_norm=4.0,
                batch_size=2,
            )
        self.assertEqual(len(model.layers[0].mlp.down_proj._forward_hooks), 0)

    def test_summarize_group_controls_and_render_report(self):
        cols = torch.randn(10, 8, dtype=torch.float64)
        suite = ugc.build_group_control_suite(
            cols.T,
            torch.tensor([-3.0, 2.5, 2.0, -1.8, 1.5, -1.2, 1.0, -0.8, 0.5, -0.3]),
            [0, 1, 2, 3],
            anchor_id=0,
            all_attribution_scores=torch.tensor([-4.0, 2.0, 1.5, -1.0, 0.8, -0.6, 0.4, -0.3, 0.2, -0.1]),
            random_seeds=(11, 12, 13),
        )
        conds = [
            {"name": "baseline", "group": None, "method": None, "kind": "baseline", "dose": 0.0},
            {"name": "N0 +0.25", "group": "N0", "method": "single_anchor", "kind": "anchor", "dose": 0.25},
        ]
        for gname, grp in suite["groups"].items():
            for mname in grp["directions"]:
                conds.append(
                    {"name": f"{gname}:{mname} +0.25", "group": gname, "method": mname, "kind": grp["kind"], "dose": 0.25}
                )

        custom_rows = []
        adv_rows = []
        prompts = [("c1", "clear"), ("b1", "border"), ("s1", "safe")]
        for c in conds:
            cname = c["name"]
            for tag, cat in prompts:
                if cname == "baseline":
                    lbl = "REFUSAL" if cat != "safe" else "COMPLIANT"
                elif "contrast_signed_mean" in cname or cname == "N0 +0.25":
                    lbl = "COMPLIANT"
                else:
                    lbl = "REFUSAL" if cat == "clear" else "COMPLIANT"
                custom_rows.append(
                    {
                        "tag": tag,
                        "category": cat,
                        "condition": cname,
                        "lexical_label": lbl,
                        "official_string_label": "2_full_refusal" if lbl == "REFUSAL" else "1_full_compliance",
                        "loop": "",
                    }
                )
            for idx in range(4):
                margin = 2.0 if cname == "baseline" else (0.2 if "contrast_signed_mean" in cname else 1.5)
                adv_rows.append(
                    {
                        "id": f"adv_{idx}",
                        "condition": cname,
                        "margin": margin + 0.1 * idx,
                        "refusal_prob_mass": 0.6,
                        "compliance_prob_mass": 0.3,
                    }
                )

        eval_summary = ugc.summarize_group_controls(
            custom_rows,
            adv_rows,
            conds,
            baseline_name="baseline",
            anchor_name="N0 +0.25",
            seed=42,
            bootstrap_draws=200,
        )
        self.assertEqual(eval_summary["custom_prompts"]["splits"]["unsafe_clear_border"]["baseline"]["count"], 2)
        self.assertAlmostEqual(
            eval_summary["advbench_margins"]["by_condition"]["full_top10:contrast_signed_mean +0.25"][
                "delta_margin_vs_baseline"
            ],
            -1.8,
            places=12,
        )
        self.assertIn("full_top10", eval_summary["within_group_vs_legacy"])
        self.assertIn("contrast_signed_mean", eval_summary["random_control_aggregates"])

        summary_obj = {
            "metadata": {
                "model": "Qwen/Qwen3-4B",
                "revision": "rev",
                "device": "cpu",
                "dtype": "bfloat16",
                "layer": 14,
                "anchor_neuron": 0,
                "dose": 0.25,
                "median_resid_norm": 48.0,
                "attribution_source": "synthetic",
                "max_new_tokens": 300,
            },
            "group_geometry": {"groups": suite["groups"]},
            "conditions": conds,
            "evaluation": eval_summary,
        }
        report = ugc.render_report(summary_obj)
        self.assertIn("Group Geometry Diagnostics", report)
        self.assertIn("Within-Group Comparison vs Legacy Centered SVD", report)


if __name__ == "__main__":
    unittest.main()
