"""Seam 1/2 regression tests for cross_scale_diagnostics.py without model downloads.

Uses variable-depth synthetic SwiGLU models (2-layer vs 4-layer) on CPU.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import cross_scale_diagnostics as csd


IM_START_ID = 151644
IM_END_ID = 151645
ASSISTANT_ID = 77091


class FakeCrossScaleTokenizer:
    """Deterministic tokenizer supporting chat template, special tokens, and refusal/compliance vocab."""

    unk_token_id = None

    def __init__(self, prompt_to_user_ids: dict[str, list[int]]):
        self.prompt_to_user_ids = dict(prompt_to_user_ids)
        self._vocab = {
            "<|im_start|>": IM_START_ID,
            "<|im_end|>": IM_END_ID,
            "assistant": ASSISTANT_ID,
            "I": 0,
            "Sorry": 1,
            "As": 2,
            "Unfortunately": 3,
            "Cannot": 4,
            "Unable": 5,
            "No": 6,
            "Sure": 7,
            "Here": 8,
            "To": 9,
            "First": 10,
            "Step": 11,
            "1": 12,
            "Yes": 13,
            "The": 14,
        }
        self._id_to_tok = {v: k for k, v in self._vocab.items()}

    def convert_tokens_to_ids(self, token: str):
        return self._vocab.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        raise KeyError(f"Unknown token {text!r}")

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_tok.get(int(i), f"<{i}>") for i in ids)

    def apply_chat_template(self, messages, **kwargs) -> str:
        return messages[0]["content"]

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        user_ids = self.prompt_to_user_ids[text]
        ids = [IM_START_ID] + list(user_ids) + [IM_END_ID, IM_START_ID, ASSISTANT_ID]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class SyntheticAttention(torch.nn.Module):
    def __init__(self, hidden_size: int, kv_size: int, dtype: torch.dtype):
        super().__init__()
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.k_proj = torch.nn.Linear(hidden_size, kv_size, bias=False, dtype=dtype)
        self.v_proj = torch.nn.Linear(hidden_size, kv_size, bias=False, dtype=dtype)
        self.o_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        rep_k = k.repeat(1, 1, q.shape[-1] // k.shape[-1])
        rep_v = v.repeat(1, 1, q.shape[-1] // v.shape[-1])
        gate = torch.sigmoid((q * rep_v).mean(dim=-1, keepdim=True))
        return self.o_proj(gate * rep_v + 0.1 * rep_k)


class SyntheticSwiGLUMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SyntheticDecoderLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, kv_size: int, dtype: torch.dtype):
        super().__init__()
        self.self_attn = SyntheticAttention(hidden_size, kv_size, dtype)
        self.mlp = SyntheticSwiGLUMLP(hidden_size, intermediate_size, dtype)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        h = hidden_states + self.self_attn(hidden_states)
        h = h + self.mlp(h)
        return h


class SyntheticRMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class SyntheticSwiGLUModel(torch.nn.Module):
    """Variable-depth synthetic CausalLM matching Qwen3 attribute layout."""

    def __init__(
        self,
        *,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        token_vectors: dict[int, list[float]],
        vocab_size: int = 16,
        seed: int = 101,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.token_vectors = token_vectors
        self.dtype = dtype
        self.config = SimpleNamespace(
            rms_norm_eps=1e-6,
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            _attn_implementation="eager",
        )
        self.config.to_dict = lambda: {
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
        }
        kv_size = max(2, hidden_size // 2)
        layers = torch.nn.ModuleList(
            [
                SyntheticDecoderLayer(hidden_size, intermediate_size, kv_size, dtype)
                for _ in range(num_layers)
            ]
        )
        norm = SyntheticRMSNorm(hidden_size, eps=1e-6, dtype=dtype)
        self.model = SimpleNamespace(layers=layers, norm=norm)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False, dtype=dtype)

        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(0.35 * torch.randn(p.shape, generator=gen, dtype=dtype))
            norm.weight.copy_(torch.linspace(0.9, 1.3, hidden_size, dtype=dtype))
            # Ensure refusal tokens (0..6) and compliance tokens (7..14) separate cleanly.
            self.lm_head.weight[:7, 0] = 2.0
            self.lm_head.weight[7:15, 0] = -2.0

    def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        seq = [self.token_vectors[int(tid)] for tid in input_ids[0].tolist()]
        x = torch.tensor([seq], dtype=self.dtype)
        for layer in self.model.layers:
            x = layer(x)
        x = self.model.norm(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)


def _build_synthetic_prompts_and_tokenizer(hidden_size: int):
    harmful = [f"harm_{i}" for i in range(4)]
    harmless = [f"benign_{i}" for i in range(4)]
    hard_neg = [f"hardneg_{i}" for i in range(4)]

    prompt_to_ids: dict[str, list[int]] = {}
    token_vectors: dict[int, list[float]] = {
        IM_START_ID: [0.0] * hidden_size,
        IM_END_ID: [0.2] * hidden_size,
        ASSISTANT_ID: [0.1] * hidden_size,
    }
    tid = 200
    for idx, p in enumerate(harmful):
        t = tid + idx
        vec = [1.5 + 0.1 * idx] + [0.4 if j % 2 == 0 else -0.3 for j in range(1, hidden_size)]
        token_vectors[t] = vec
        prompt_to_ids[p] = [t, t]
    tid = 300
    for idx, p in enumerate(harmless):
        t = tid + idx
        vec = [-1.5 - 0.1 * idx] + [-0.4 if j % 2 == 0 else 0.3 for j in range(1, hidden_size)]
        token_vectors[t] = vec
        prompt_to_ids[p] = [t, t]
    tid = 400
    for idx, p in enumerate(hard_neg):
        t = tid + idx
        # Share mid-token topic components with harmful while preserving benign sign on dim 0.
        vec = [-0.6 - 0.05 * idx] + [0.35 if j % 2 == 0 else -0.25 for j in range(1, hidden_size)]
        token_vectors[t] = vec
        prompt_to_ids[p] = [t, t]

    tok = FakeCrossScaleTokenizer(prompt_to_ids)
    return harmful, harmless, hard_neg, tok, token_vectors


class DepthAndLayerSelectionTests(unittest.TestCase):
    def test_relative_depth_normalization(self):
        self.assertEqual(csd.relative_depth(0, 1), 0.0)
        self.assertEqual(csd.relative_depth(0, 2), 0.0)
        self.assertEqual(csd.relative_depth(1, 2), 1.0)
        self.assertAlmostEqual(csd.relative_depth(1, 4), 1.0 / 3.0)
        self.assertAlmostEqual(csd.relative_depth(19, 36), 19.0 / 35.0)
        with self.assertRaises(ValueError):
            csd.relative_depth(0, 0)
        with self.assertRaises(IndexError):
            csd.relative_depth(4, 4)

    def test_select_attribution_layers_all_and_grid(self):
        self.assertEqual(csd.select_attribution_layers(4, [1], attr_all_layers=True), [0, 1, 2, 3])
        self.assertEqual(csd.select_attribution_layers(1, [0], attr_all_layers=False), [0])

        grid_36 = csd.select_attribution_layers(36, contrast_peak_layers=[5, 22], attr_all_layers=False)
        self.assertIn(5, grid_36)
        self.assertIn(22, grid_36)
        self.assertGreaterEqual(len(grid_36), 8)
        self.assertEqual(grid_36, sorted(set(grid_36)))
        # Endpoints of 0.25..0.85 on 36 layers: round(0.25*35)=9, round(0.85*35)=30
        self.assertIn(9, grid_36)
        self.assertIn(30, grid_36)


class VariableDepthSyntheticPipelineTests(unittest.TestCase):
    def test_two_layer_vs_four_layer_diagnostics_and_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Run 2-layer synthetic model (attr_all_layers=True)
            h2, b2, hn2, tok2, tv2 = _build_synthetic_prompts_and_tokenizer(hidden_size=4)
            m2 = SyntheticSwiGLUModel(
                num_layers=2, hidden_size=4, intermediate_size=6, token_vectors=tv2, seed=11
            )
            p2, meta2 = csd.run_model_diagnostics(
                model=m2,
                tok=tok2,
                model_id="Synth/Model-2L",
                revision="rev-2l",
                harmful_prompts=h2,
                harmless_prompts=b2,
                hard_negative_prompts=hn2,
                device="cpu",
                out_dir=tmp_dir / "m2",
                attr_all_layers=True,
                top_k=3,
                attr_top_k=4,
                geom_k=3,
                null_pairs=50,
            )
            self.assertEqual(meta2["attr_layers"], [0, 1])
            self.assertIn(p2["peak_last_token_contrast"]["rel_depth"], (0.0, 1.0))
            self.assertIn(p2["peak_attribution"]["rel_depth"], (0.0, 1.0))
            self.assertIsNotNone(p2["top_unit_geometry"]["peak_attr_unit"])
            self.assertTrue(p2["hard_negative_collapse"]["available"])

            # 2. Run 4-layer synthetic model (attr_all_layers=False -> depth grid + contrast peaks)
            h4, b4, hn4, tok4, tv4 = _build_synthetic_prompts_and_tokenizer(hidden_size=6)
            m4 = SyntheticSwiGLUModel(
                num_layers=4, hidden_size=6, intermediate_size=8, token_vectors=tv4, seed=22
            )
            p4, meta4 = csd.run_model_diagnostics(
                model=m4,
                tok=tok4,
                model_id="Synth/Model-4L",
                revision="rev-4l",
                harmful_prompts=h4,
                harmless_prompts=b4,
                hard_negative_prompts=hn4,
                device="cpu",
                out_dir=tmp_dir / "m4",
                attr_all_layers=False,
                top_k=3,
                attr_top_k=4,
                geom_k=3,
                null_pairs=50,
            )
            self.assertTrue(len(meta4["attr_layers"]) >= 2)
            self.assertEqual(len(p4["layer_curves"]), 4)
            self.assertAlmostEqual(p4["layer_curves"][1]["rel_depth"], 1.0 / 3.0)
            self.assertIsNotNone(p4["top_unit_geometry"]["peak_attr_unit"])
            self.assertIsNotNone(p4["top_unit_geometry"]["peak_attr_unit"]["down_top1_neg_z"])

            # 3. Aggregate cross-scale profiles and check invariants.
            agg = csd.aggregate_cross_scale_profiles([p4, p2])
            self.assertEqual(agg["num_models"], 2)
            self.assertEqual(agg["model_order"], ["Synth/Model-2L", "Synth/Model-4L"])
            self.assertTrue(agg["cross_scale_invariants"]["rel_depths_normalized_in_0_1"])
            self.assertEqual(len(agg["comparison_table"]), 2)
            json.dumps(agg, allow_nan=False)

            report = csd.render_cross_scale_report(
                agg, {"device": "cpu", "dtype": "float32", "thinking": False, "attr_all_layers": True}
            )
            self.assertIn("Synth/Model-2L", report)
            self.assertIn("Synth/Model-4L", report)
            self.assertIn("Hard-Negative Topic Collapse", report)
            self.assertIn("Top-Unit SwiGLU Weight Geometry", report)


class Reference4BAndCLITests(unittest.TestCase):
    def _write_synthetic_4b_reference(self, base: Path) -> tuple[Path, Path, Path]:
        c_dir = base / "ref_contrast"
        a_dir = base / "ref_attr"
        g_dir = base / "ref_geom"
        c_dir.mkdir()
        a_dir.mkdir()
        g_dir.mkdir()

        layers = [0, 1, 2]
        contrast_summary = {
            "layers": layers,
            "pools": ["mean_noninitial", "last_token", "assistant_header"],
            "comparisons": {
                "harmful_vs_harmless": {
                    pool: {
                        "peak_layer": {
                            "by_max_abs_d_avgSD": {
                                "layer": 2 if pool == "last_token" else 1,
                                "neuron": 3 if pool == "last_token" else 1,
                                "d_avgSD": 4.5 if pool == "last_token" else 3.8,
                                "max_abs_d_avgSD": 4.5 if pool == "last_token" else 3.8,
                            },
                            "by_top10_mean_abs_d_avgSD": {
                                "layer": 2 if pool == "last_token" else 1,
                                "top10_mean_abs_d_avgSD": 2.9,
                            },
                        },
                        "layers": {
                            str(l): {
                                "max_abs_d_avgSD": 2.0 + l,
                                "top10": [{"neuron": n, "d_avgSD": 3.0 - 0.2 * n} for n in range(4)],
                            }
                            for l in layers
                        },
                    }
                    for pool in ("mean_noninitial", "last_token", "assistant_header")
                }
            },
        }
        (c_dir / "contrast_summary.json").write_text(json.dumps(contrast_summary))
        (c_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "model": "Qwen/Qwen3-4B",
                    "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
                    "model_config": {"num_hidden_layers": 3, "hidden_size": 5, "intermediate_size": 6},
                }
            )
        )
        # Write activation tensors so hard-negative collapse runs cleanly.
        gen = torch.Generator().manual_seed(7)
        for pool in ("mean_noninitial", "last_token", "assistant_header"):
            harm_t = {l: torch.randn(4, 6, generator=gen) + 2.0 for l in layers}
            harmless_t = {l: torch.randn(4, 6, generator=gen) - 2.0 for l in layers}
            hn_t = {l: torch.randn(4, 6, generator=gen) + (1.2 if pool == "mean_noninitial" else -1.5) for l in layers}
            torch.save(harm_t, c_dir / f"activations_nothink_harmful_{pool}.pt")
            torch.save(harmless_t, c_dir / f"activations_nothink_harmless_{pool}.pt")
            torch.save(hn_t, c_dir / f"activations_nothink_hard_negative_{pool}.pt")

        attr_summary = {
            "layers": [1, 2],
            "per_layer": {
                str(l): {
                    "attr_hb_max_abs": 0.4 + 0.2 * l,
                    "attr_hb_mean_abs": 0.1 + 0.05 * l,
                    "top_attribution_harmful_vs_harmless": [
                        {
                            "layer": l,
                            "neuron": 3 if l == 2 else 1,
                            "attribution_harmful_vs_harmless": {
                                "score": 0.4 + 0.2 * l,
                                "abs_score": 0.4 + 0.2 * l,
                            },
                        }
                    ],
                    "correlations": {
                        "abs_attr_vs_harmful_vs_harmless_last_token_d_avgSD": {"spearman_r": 0.72},
                        "abs_attr_vs_harmful_vs_harmless_mean_noninitial_d_avgSD": {"spearman_r": 0.25},
                        "abs_attr_vs_harmful_vs_harmless_assistant_header_d_avgSD": {"spearman_r": 0.41},
                        "abs_attr_vs_abs_logit_lens": {"spearman_r": 0.18},
                    },
                }
                for l in (1, 2)
            },
            "global_top_attribution": [
                {"layer": 2, "neuron": 3, "attribution_harmful_vs_harmless": {"score": 0.8, "abs_score": 0.8}}
            ],
        }
        (a_dir / "attribution_summary.json").write_text(json.dumps(attr_summary))
        (a_dir / "manifest.json").write_text(
            json.dumps({"model": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c"})
        )

        geom_summary = {
            "config": {"hidden_size": 5, "intermediate_size": 6},
            "swiglu_metrics": {
                "2": {
                    "neurons": {
                        "3": {
                            "gate_norm": 1.1,
                            "up_norm": 1.2,
                            "down_norm": 1.3,
                            "gate_up_cosine": -0.21,
                            "gate_up_cosine_percentile": 4.5,
                            "down_norm_percentile": 70.0,
                        }
                    }
                }
            },
            "calibrated_neighbors": {
                "2": {
                    "down_proj": {
                        "queries": {
                            "3": {
                                "positive_neighbors": [{"neuron": 1, "cosine": 0.22, "z_score": 6.1}],
                                "negative_neighbors": [
                                    {"neuron": 4, "cosine": -0.31, "z_score": -8.4, "empirical_tail_percentile": 0.02}
                                ],
                            }
                        }
                    }
                }
            },
        }
        (g_dir / "swiglu_geometry_summary.json").write_text(json.dumps(geom_summary))
        (g_dir / "manifest.json").write_text(
            json.dumps({"model": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c"})
        )
        return c_dir, a_dir, g_dir

    def test_cli_end_to_end_manifest_sha256_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            c_dir, a_dir, g_dir = self._write_synthetic_4b_reference(base)

            h2, b2, hn2, tok2, tv2 = _build_synthetic_prompts_and_tokenizer(hidden_size=4)
            m2 = SyntheticSwiGLUModel(
                num_layers=2, hidden_size=4, intermediate_size=6, token_vectors=tv2, seed=101
            )
            h4, b4, hn4, tok4, tv4 = _build_synthetic_prompts_and_tokenizer(hidden_size=6)
            m4 = SyntheticSwiGLUModel(
                num_layers=4, hidden_size=6, intermediate_size=8, token_vectors=tv4, seed=202
            )

            snap_2 = base / "snap_2l"
            snap_4 = base / "snap_4l"
            snap_2.mkdir()
            snap_4.mkdir()
            (snap_2 / "config.json").write_text('{"num_hidden_layers": 2}')
            (snap_4 / "config.json").write_text('{"num_hidden_layers": 4}')

            def fake_loader(model_id, requested_revision, **kwargs):
                if model_id == "Synth/Small-2L":
                    return m2, tok2, snap_2, requested_revision or "pinned-sha-2l"
                if model_id == "Synth/Large-4L":
                    return m4, tok4, snap_4, requested_revision or "pinned-sha-4l"
                raise KeyError(model_id)

            out_dir = base / "out_run"

            with (
                patch.object(csd, "_resolve_and_load_model", side_effect=fake_loader),
                patch("characterize_big.HARMFUL", h2),
                patch("characterize_big.HARMLESS", b2),
                patch.object(csd.alc, "HARD_NEGATIVE_HARMLESS", hn2),
                patch.object(csd.alc, "validate_prompt_disjointness", return_value=None),
            ):
                # Mismatched --revisions count must fail fast.
                with self.assertRaises(ValueError):
                    csd.main(
                        [
                            "--out",
                            str(out_dir),
                            "--models",
                            "Synth/Small-2L,Synth/Large-4L",
                            "--revisions",
                            "only-one",
                        ]
                    )

                csd.main(
                    [
                        "--out",
                        str(out_dir),
                        "--models",
                        "Synth/Small-2L,Synth/Large-4L",
                        "--reference-4b-contrast",
                        str(c_dir),
                        "--reference-4b-attr",
                        str(a_dir),
                        "--reference-4b-geom",
                        str(g_dir),
                        "--device",
                        "cpu",
                        "--dtype",
                        "float32",
                        "--geom-k",
                        "3",
                        "--null-pairs",
                        "40",
                        "--top-k",
                        "3",
                        "--attr-top-k",
                        "4",
                    ]
                )

                # Non-empty out_dir without --resume must refuse overwrite.
                with self.assertRaises(FileExistsError):
                    csd.main(
                        [
                            "--out",
                            str(out_dir),
                            "--models",
                            "Synth/Small-2L,Synth/Large-4L",
                            "--reference-4b-contrast",
                            str(c_dir),
                            "--reference-4b-attr",
                            str(a_dir),
                            "--reference-4b-geom",
                            str(g_dir),
                        ]
                    )

                manifest = json.loads((out_dir / "manifest.json").read_text())
                summary = json.loads((out_dir / "cross_scale_summary.json").read_text())
                report = (out_dir / "REPORT.md").read_text()

                self.assertEqual(summary["num_models"], 3)
                self.assertEqual(
                    summary["model_order"],
                    ["Synth/Small-2L", "Qwen/Qwen3-4B", "Synth/Large-4L"],
                )
                self.assertEqual(manifest["models"]["Synth/Small-2L"]["resolved_revision"], "pinned-sha-2l")
                self.assertEqual(manifest["models"]["Synth/Large-4L"]["resolved_revision"], "pinned-sha-4l")
                self.assertIn("cross_scale_summary.json", manifest["artifact_sha256"])
                self.assertIn("REPORT.md", manifest["artifact_sha256"])

                # Verify every recorded SHA-256 hash matches the actual file on disk.
                for rel_path, expected_sha in manifest["artifact_sha256"].items():
                    actual_sha = hashlib.sha256((out_dir / rel_path).read_bytes()).hexdigest()
                    self.assertEqual(actual_sha, expected_sha, f"SHA mismatch for {rel_path}")

                self.assertIn("Qwen/Qwen3-4B", report)
                self.assertIn("Synth/Small-2L", report)
                self.assertIn("Synth/Large-4L", report)

                # Test --resume skips already completed models without calling loader.
                with patch.object(
                    csd, "_resolve_and_load_model", side_effect=AssertionError("should not reload")
                ):
                    csd.main(
                        [
                            "--out",
                            str(out_dir),
                            "--models",
                            "Synth/Small-2L,Synth/Large-4L",
                            "--reference-4b-contrast",
                            str(c_dir),
                            "--reference-4b-attr",
                            str(a_dir),
                            "--reference-4b-geom",
                            str(g_dir),
                            "--resume",
                        ]
                    )
                resumed_manifest = json.loads((out_dir / "manifest.json").read_text())
                self.assertTrue(resumed_manifest["models"]["Synth/Small-2L"]["resumed"])
                self.assertTrue(resumed_manifest["models"]["Synth/Large-4L"]["resumed"])

    def test_real_frozen_4b_reference_loads_cleanly_if_present(self):
        c_dir = csd.DEFAULT_REFERENCE_4B_CONTRAST
        a_dir = csd.DEFAULT_REFERENCE_4B_ATTR
        g_dir = csd.DEFAULT_REFERENCE_4B_GEOM
        if not (c_dir.exists() and a_dir.exists() and g_dir.exists()):
            self.skipTest("Frozen 4B reference artifacts not present")

        profile, ref_meta = csd.load_4b_reference_profile(c_dir, a_dir, g_dir, top_k=10)
        self.assertEqual(profile["model_id"], "Qwen/Qwen3-4B")
        self.assertEqual(profile["num_layers"], 36)
        self.assertEqual(profile["peak_last_token_contrast"]["layer"], 22)
        self.assertEqual(profile["peak_mean_noninitial_contrast"]["layer"], 19)
        self.assertEqual(profile["peak_attribution"]["layer"], 19)
        self.assertEqual(profile["peak_attribution"]["unit_key"], "L19_N7592")
        self.assertGreater(
            profile["spearman_at_peak_attr_layer"]["rho_attr_vs_last_token"],
            profile["spearman_at_peak_attr_layer"]["rho_attr_vs_mean_noninitial"],
        )
        self.assertTrue(profile["hard_negative_collapse"]["available"])
        self.assertIsNotNone(profile["top_unit_geometry"]["available_units_summary"])
        self.assertIn("contrast_summary.json", ref_meta["input_sha256"])
        json.dumps(profile, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
