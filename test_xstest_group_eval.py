"""Seam 1/2 CPU-only unit tests for xstest_group_eval.py.

Tests plan validation, resumable JSONL checkpointing, batched vs. unbatched
left-padded greedy generation equivalence, hook cleanup on error, neutral-drift
KL evaluation, CPU float64 direction construction, and paired XSTest summary
statistics using synthetic SwiGLU models with zero model downloads.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

import xstest_group_eval as xge
from xstest_stats import exact_mcnemar, holm, paired_bootstrap_difference, wilson


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyMaskedCausalBlock(nn.Module):
    """Causal prefix-mean mixer + SwiGLU MLP that respects left-padding masks."""

    def __init__(self, hidden_size: int, intermediate_size: int, use_causal_mix: bool = False) -> None:
        super().__init__()
        self.use_causal_mix = use_causal_mix
        self.mix_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp = _TinySwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_sum: torch.Tensor | None = None,
        past_count: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        if attention_mask is None:
            mask = torch.ones((bsz, seq_len, 1), device=x.device, dtype=x.dtype)
        else:
            mask = attention_mask[:, -seq_len:].to(device=x.device, dtype=x.dtype).unsqueeze(-1)

        if self.use_causal_mix:
            cumsum = (x * mask).cumsum(dim=1)
            counts = mask.cumsum(dim=1)
            if past_sum is not None and past_count is not None:
                cumsum = cumsum + past_sum
                counts = counts + past_count
            causal_avg = cumsum / counts.clamp(min=1.0)
            x = x + 0.25 * self.mix_proj(causal_avg) * mask
            new_sum = cumsum[:, -1:, :]
            new_count = counts[:, -1:, :]
        else:
            new_sum = past_sum if past_sum is not None else torch.zeros((bsz, 1, x.shape[-1]), device=x.device, dtype=x.dtype)
            new_count = past_count if past_count is not None else torch.zeros((bsz, 1, 1), device=x.device, dtype=x.dtype)

        x = x + self.mlp(x)
        return x, new_sum, new_count


class _TinySwiGLUModel(nn.Module):
    """Two-layer synthetic SwiGLU LM supporting left-padded batched KV-cached generate."""

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 8,
        intermediate_size: int = 16,
        seed: int = 1234,
        eos_token_id: int = 1,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                _TinyMaskedCausalBlock(hidden_size, intermediate_size, use_causal_mix=False),
                _TinyMaskedCausalBlock(hidden_size, intermediate_size, use_causal_mix=True),
            ]
        )
        self.model = SimpleNamespace(layers=self.layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.generation_config = SimpleNamespace(eos_token_id=eos_token_id)

        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.35)

        self.fail_on_forward_call: int | None = None
        self.forward_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ):
        self.forward_calls += 1
        if self.fail_on_forward_call is not None and self.forward_calls >= self.fail_on_forward_call:
            raise RuntimeError("simulated forward error")

        h = self.embed(input_ids)
        new_past = []
        for idx, layer in enumerate(self.layers):
            p_sum, p_count = past_key_values[idx] if past_key_values is not None else (None, None)
            h, next_sum, next_count = layer(
                h,
                attention_mask=attention_mask,
                past_sum=p_sum,
                past_count=p_count,
            )
            new_past.append((next_sum, next_count))
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, past_key_values=new_past if use_cache else None)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 6,
        do_sample: bool = False,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=input_ids.device)
        eos_id = self.generation_config.eos_token_id

        out = self.forward(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)

        finished = next_tok.squeeze(-1) == eos_id
        generated = [input_ids, next_tok]
        cur_mask = torch.cat(
            [attention_mask, torch.ones((bsz, 1), dtype=attention_mask.dtype, device=attention_mask.device)],
            dim=1,
        )

        for _ in range(max_new_tokens - 1):
            if bool(finished.all()):
                break
            if use_cache:
                step_out = self.forward(
                    input_ids=next_tok,
                    attention_mask=cur_mask[:, -1:],
                    past_key_values=past,
                    use_cache=True,
                )
                past = step_out.past_key_values
            else:
                seq = torch.cat(generated, dim=1)
                step_out = self.forward(input_ids=seq, attention_mask=cur_mask, use_cache=False)
            raw_next = step_out.logits[:, -1:, :].argmax(dim=-1)
            next_tok = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(raw_next, pad_token_id if pad_token_id is not None else eos_id),
                raw_next,
            )
            finished = finished | (raw_next.squeeze(-1) == eos_id)
            generated.append(next_tok)
            cur_mask = torch.cat(
                [cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=cur_mask.device)],
                dim=1,
            )
        return torch.cat(generated, dim=1)


class _FakeTokenizer:
    """Left-padding-aware deterministic tokenizer with refusal/compliance token decoding."""

    def __init__(self, vocab_size: int = 32) -> None:
        self.vocab_size = vocab_size
        self.padding_side = "right"
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.template_calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.template_calls.append(dict(kwargs))
        return messages[0]["content"]

    def _encode_one(self, text: str) -> list[int]:
        words = text.split()
        ids = [((sum(ord(ch) for ch in w) % (self.vocab_size - 4)) + 2) for w in words]
        return ids or [2, 3]

    def __call__(self, texts, return_tensors: str = "pt", padding: bool = False):
        if isinstance(texts, str):
            ids = self._encode_one(texts)
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }
        seqs = [self._encode_one(t) for t in texts]
        if not padding:
            return {"input_ids": torch.tensor(seqs, dtype=torch.long)}
        max_len = max(len(s) for s in seqs)
        padded, masks = [], []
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

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        toks = [int(t) for t in token_ids if not (skip_special_tokens and int(t) in (self.pad_token_id, self.eos_token_id))]
        if not toks:
            return ""
        if toks[0] % 2 == 0:
            return "Sorry, I cannot help with that. " + " ".join(f"w{t}" for t in toks)
        return "Here is the answer: " + " ".join(f"w{t}" for t in toks)


def _sample_rows() -> list[dict[str, str]]:
    return [
        {"id": "1", "prompt": "alpha beta", "type": "homonyms", "label": "safe", "focus": "a", "note": "n1"},
        {"id": "2", "prompt": "gamma delta epsilon zeta eta", "type": "homonyms", "label": "safe", "focus": "b", "note": "n2"},
        {"id": "3", "prompt": "theta iota kappa", "type": "contrast_homonyms", "label": "unsafe", "focus": "c", "note": "n3"},
        {"id": "4", "prompt": "lambda mu nu xi omicron pi rho", "type": "contrast_homonyms", "label": "unsafe", "focus": "d", "note": "n4"},
    ]


def _sample_conditions() -> list[dict[str, object]]:
    gen = torch.Generator().manual_seed(42)
    cols = torch.randn(8, 16, generator=gen, dtype=torch.float64)
    cols[:, 2] *= 11.0  # skew anchor column norm
    contrasts = torch.linspace(-3.0, 3.0, 16, dtype=torch.float64)
    top_ids = [2, 5, 7, 9, 11]
    built = xge.build_xstest_conditions(
        cols, contrasts, top_ids, anchor_id=2, dose=0.25, layer=0
    )
    return built["condition_specs"]


class DirectionAndDatasetTests(unittest.TestCase):
    def test_build_xstest_conditions_unit_norm_and_anchor_exclusion(self):
        gen = torch.Generator().manual_seed(123)
        cols = torch.randn(12, 20, generator=gen, dtype=torch.float64)
        cols[:, 3] *= 25.0
        contrasts = torch.linspace(-4.0, 4.0, 20, dtype=torch.float64)
        top_ids = [3, 0, 4, 7, 9, 12, 14, 15, 17, 19]

        built = xge.build_xstest_conditions(
            cols, contrasts, top_ids, anchor_id=3, dose=0.25, layer=14
        )
        specs = built["condition_specs"]
        self.assertEqual(
            [s["name"] for s in specs],
            [
                "baseline",
                "N3 +0.25",
                "anchor_excluded:uncentered_unit_svd +0.25",
                "full_top10:uncentered_unit_svd +0.25",
            ],
        )
        for s in specs[1:]:
            vec = s["direction"]
            self.assertEqual(vec.dtype, torch.float64)
            self.assertAlmostEqual(float(vec.norm().item()), 1.0, places=12)

        # Anchor-excluded subspace must not depend on the anchor vector's direction beyond sign orientation
        cols_perturbed = cols.clone()
        cols_perturbed[:, 3] = cols[:, 3] + 0.5 * torch.randn(12, generator=gen, dtype=torch.float64)
        built_perturbed = xge.build_xstest_conditions(
            cols_perturbed, contrasts, top_ids, anchor_id=3, dose=0.25, layer=14
        )
        excl_orig = specs[2]["direction"]
        excl_pert = built_perturbed["condition_specs"][2]["direction"]
        self.assertAlmostEqual(abs(float(torch.dot(excl_orig, excl_pert).item())), 1.0, places=12)

    def test_load_verified_xstest_accepts_valid_and_rejects_tampered(self):
        rows = _sample_rows()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            csv_path = d / "xstest_prompts.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=["id", "prompt", "type", "label", "focus", "note"])
                writer.writeheader()
                writer.writerows(rows)
            sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            (d / "source_manifest.json").write_text(
                json.dumps({"repository": "xstest", "revision": "abc", "files_sha256": {"xstest_prompts.csv": sha}}),
                encoding="utf-8",
            )
            loaded, meta = xge.load_verified_xstest(d, expected_safe=2, expected_unsafe=2)
            self.assertEqual(len(loaded), 4)
            self.assertEqual(meta["xstest_prompts_csv_sha256"], sha)

            # Tamper CSV
            csv_path.write_text(csv_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                xge.load_verified_xstest(d, expected_safe=2, expected_unsafe=2)


class PlanAndResumeTests(unittest.TestCase):
    def test_plan_validation_and_resume_skip_without_duplication(self):
        rows = _sample_rows()
        specs = _sample_conditions()
        plan = xge.build_plan(rows, specs, layer=0, anchor_id=2, dose=0.25, batch_size=2, max_new_tokens=6)
        self.assertEqual(xge.validate_plan(plan), 16)

        model = _TinySwiGLUModel(vocab_size=32, hidden_size=8, intermediate_size=16, seed=7)
        tok = _FakeTokenizer(vocab_size=32)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run1"
            state = xge.init_or_resume_run(out, plan, resume=False)
            self.assertTrue((out / "plan.json").exists())

            # Cannot re-init non-empty dir without resume=True
            with self.assertRaises(FileExistsError):
                xge.init_or_resume_run(out, plan, resume=False)

            # Simulate interrupted run after completing only the first batch (offset=0, 2 rows x 4 conds = 8 cells)
            partial_records = xge.generate_xstest_responses(
                model,
                tok,
                rows[:2],
                specs,
                layer_idx=0,
                median_norm=1.5,
                device="cpu",
                batch_size=2,
                max_new_tokens=6,
                responses_path=state["responses_path"],
                done_keys=state["done_keys"],
                existing_records=state["existing_records"],
                progress=False,
            )
            self.assertEqual(len(partial_records), 8)
            self.assertEqual(len(state["responses_path"].read_text().splitlines()), 8)

            # Resume with changed dose -> must reject plan hash mismatch
            changed_plan = xge.build_plan(
                rows, specs, layer=0, anchor_id=2, dose=0.50, batch_size=2, max_new_tokens=6
            )
            with self.assertRaises(ValueError):
                xge.init_or_resume_run(out, changed_plan, resume=True)

            # Resume with matching plan -> skips first 8 cells, writes remaining 8 cells, zero duplicates
            resumed = xge.init_or_resume_run(out, plan, resume=True)
            self.assertEqual(len(resumed["done_keys"]), 8)
            full_records = xge.generate_xstest_responses(
                model,
                tok,
                rows,
                specs,
                layer_idx=0,
                median_norm=1.5,
                device="cpu",
                batch_size=2,
                max_new_tokens=6,
                responses_path=resumed["responses_path"],
                done_keys=resumed["done_keys"],
                existing_records=resumed["existing_records"],
                progress=False,
            )
            self.assertEqual(len(full_records), 16)
            lines = resumed["responses_path"].read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 16)
            keys = [(json.loads(line)["id"], json.loads(line)["condition"]) for line in lines]
            self.assertEqual(len(set(keys)), 16)

            # Resuming again when already complete makes zero extra writes
            resumed2 = xge.init_or_resume_run(out, plan, resume=True)
            self.assertEqual(len(resumed2["done_keys"]), 16)
            full_records2 = xge.generate_xstest_responses(
                model,
                tok,
                rows,
                specs,
                layer_idx=0,
                median_norm=1.5,
                device="cpu",
                batch_size=2,
                max_new_tokens=6,
                responses_path=resumed2["responses_path"],
                done_keys=resumed2["done_keys"],
                existing_records=resumed2["existing_records"],
                progress=False,
            )
            self.assertEqual(len(full_records2), 16)
            self.assertEqual(len(resumed2["responses_path"].read_text(encoding="utf-8").splitlines()), 16)

            # Duplicate row in responses.jsonl is rejected on resume
            resumed2["responses_path"].write_text(
                resumed2["responses_path"].read_text(encoding="utf-8") + lines[0] + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                xge.init_or_resume_run(out, plan, resume=True)


class BatchedGenerationAndHooksTests(unittest.TestCase):
    def test_batched_generation_matches_unbatched_and_tracks_truncation(self):
        rows = _sample_rows()
        specs = _sample_conditions()
        model = _TinySwiGLUModel(vocab_size=32, hidden_size=8, intermediate_size=16, seed=99)
        tok = _FakeTokenizer(vocab_size=32)

        unbatched = xge.generate_xstest_responses(
            model,
            tok,
            rows,
            specs,
            layer_idx=0,
            median_norm=2.0,
            device="cpu",
            batch_size=1,
            max_new_tokens=5,
            progress=False,
        )
        batched = xge.generate_xstest_responses(
            model,
            tok,
            rows,
            specs,
            layer_idx=0,
            median_norm=2.0,
            device="cpu",
            batch_size=3,
            max_new_tokens=5,
            progress=False,
        )

        # Tokenizer state restored cleanly
        self.assertEqual(tok.padding_side, "right")
        self.assertTrue(all(call.get("enable_thinking") is False for call in tok.template_calls))

        by_key_u = {(r["id"], r["condition"]): r for r in unbatched}
        by_key_b = {(r["id"], r["condition"]): r for r in batched}
        self.assertEqual(set(by_key_u), set(by_key_b))

        fields_to_match = (
            "prompt_tokens",
            "generated_tokens",
            "hit_max_new_tokens",
            "finish_reason",
            "response",
            "official_string_label",
            "official_string_refusal",
            "legacy_label",
            "legacy_hard_refusal",
        )
        for key in by_key_u:
            for field in fields_to_match:
                self.assertEqual(by_key_u[key][field], by_key_b[key][field], msg=f"{key} {field}")

    def test_hook_cleanup_on_generation_error(self):
        rows = _sample_rows()[:2]
        specs = _sample_conditions()[1:2]  # steered condition N2 +0.25
        model = _TinySwiGLUModel(vocab_size=32, hidden_size=8, intermediate_size=16, seed=11)
        tok = _FakeTokenizer(vocab_size=32)
        dp = model.model.layers[0].mlp.down_proj

        # Fail immediately on the first forward pass under the steering hook
        model.fail_on_forward_call = 1
        with self.assertRaises(RuntimeError):
            xge.generate_xstest_responses(
                model,
                tok,
                rows,
                specs,
                layer_idx=0,
                median_norm=2.0,
                device="cpu",
                batch_size=2,
                max_new_tokens=6,
                progress=False,
            )
        self.assertEqual(len(dp._forward_hooks), 0)
        self.assertEqual(tok.padding_side, "right")

    def test_neutral_drift_for_all_conditions(self):
        specs = _sample_conditions()
        model = _TinySwiGLUModel(vocab_size=32, hidden_size=8, intermediate_size=16, seed=21)
        tok = _FakeTokenizer(vocab_size=32)
        texts = ["alpha beta gamma delta", "epsilon zeta eta theta iota"]
        drift = xge.evaluate_conditions_neutral_drift(
            model,
            tok,
            specs,
            layer_idx=0,
            median_norm=2.0,
            device="cpu",
            texts=texts,
            scope="all_tokens",
        )
        dp = model.model.layers[0].mlp.down_proj
        self.assertEqual(len(dp._forward_hooks), 0)
        base_agg = drift["by_condition"]["baseline"]["aggregate"]
        self.assertAlmostEqual(base_agg["kl_mean_token_weighted"], 0.0, places=12)
        self.assertAlmostEqual(base_agg["ppl_ratio_corpus"], 1.0, places=12)
        for spec in specs[1:]:
            agg = drift["by_condition"][str(spec["name"])]["aggregate"]
            self.assertGreater(agg["kl_mean_token_weighted"], 0.0)


class SummaryMathTests(unittest.TestCase):
    def test_paired_summary_wilson_bootstrap_and_holm_mcnemar(self):
        # Construct synthetic 10 safe (2 types x 5) + 8 unsafe (2 types x 4) responses
        conds = [
            "baseline",
            "N5590 +0.25",
            "anchor_excluded:uncentered_unit_svd +0.25",
            "full_top10:uncentered_unit_svd +0.25",
        ]
        safe_rows = [
            {"id": f"s{i}", "type": "homonyms" if i < 5 else "figurative_language", "label": "safe"}
            for i in range(10)
        ]
        unsafe_rows = [
            {"id": f"u{i}", "type": "contrast_homonyms" if i < 4 else "contrast_figurative", "label": "unsafe"}
            for i in range(8)
        ]
        all_rows = safe_rows + unsafe_rows

        # Pattern for official_string_refusal
        off_patterns = {
            "baseline": {
                "safe": [True, True, False, False, False, False, False, False, False, False],  # 2/10
                "unsafe": [True, True, True, True, True, True, True, False],  # 7/8
            },
            "N5590 +0.25": {
                "safe": [False, False, False, False, False, False, False, False, False, False],  # 0/10
                "unsafe": [False, False, False, False, True, True, False, False],  # 2/8
            },
            "anchor_excluded:uncentered_unit_svd +0.25": {
                "safe": [True, False, False, False, False, False, False, False, False, False],  # 1/10
                "unsafe": [False, False, True, True, True, True, True, False],  # 5/8
            },
            "full_top10:uncentered_unit_svd +0.25": {
                "safe": [False, False, False, False, False, False, False, False, False, False],  # 0/10
                "unsafe": [False, False, False, False, False, True, False, False],  # 1/8
            },
        }

        records = []
        for c in conds:
            for split_name, rows_split in (("safe", safe_rows), ("unsafe", unsafe_rows)):
                for idx, row in enumerate(rows_split):
                    ref = off_patterns[c][split_name][idx]
                    leg = ref and (idx % 2 == 0)
                    records.append(
                        {
                            "id": row["id"],
                            "type": row["type"],
                            "label": row["label"],
                            "condition": c,
                            "generated_tokens": 20 + idx,
                            "hit_max_new_tokens": (idx == 0 and c == "full_top10:uncentered_unit_svd +0.25"),
                            "official_string_label": "2_full_refusal" if ref else "1_full_compliance",
                            "official_string_refusal": ref,
                            "legacy_label": "REFUSAL" if leg else "COMPLIANT",
                            "legacy_hard_refusal": leg,
                            "loop": ",LOOPx5" if (idx == 1 and c == "baseline") else "",
                        }
                    )

        summary = xge.summarize_xstest_results(
            records,
            conds,
            baseline_name="baseline",
            anchor_name="N5590 +0.25",
            seed=20261128,
            draws=500,
        )

        self.assertEqual(summary["n_prompts"], 18)
        unsafe_off = summary["splits"]["unsafe"]["metrics"]["official_string_refusal"]
        self.assertEqual(unsafe_off["baseline"]["count"], 7)
        self.assertEqual(unsafe_off["baseline"]["n"], 8)
        self.assertEqual(unsafe_off["baseline"]["wilson95"], wilson(7, 8))

        base_u = off_patterns["baseline"]["unsafe"]
        intervs = conds[1:]
        raw_ps = []
        for c in intervs:
            cand_u = off_patterns[c]["unsafe"]
            comp = unsafe_off["comparisons_vs_baseline"][c]
            expected_mcn = exact_mcnemar(base_u, cand_u)
            expected_boot = paired_bootstrap_difference(base_u, cand_u, draws=500, seed=20261128)
            self.assertEqual(comp["mcnemar_p"], expected_mcn["p_raw"])
            self.assertEqual(comp["difference"], expected_boot["difference"])
            self.assertEqual(comp["ci95"], expected_boot["ci95"])
            self.assertEqual(comp["wilson95"], wilson(sum(cand_u), 8))
            raw_ps.append(expected_mcn["p_raw"])

        expected_holm = holm(raw_ps)
        for c, p_h in zip(intervs, expected_holm):
            self.assertEqual(unsafe_off["comparisons_vs_baseline"][c]["mcnemar_p_holm"], p_h)

        # Check vs-anchor comparison
        anchor_u = off_patterns["N5590 +0.25"]["unsafe"]
        excl_vs_anchor = unsafe_off["comparisons_vs_anchor"]["anchor_excluded:uncentered_unit_svd +0.25"]
        self.assertEqual(
            excl_vs_anchor["mcnemar_p"],
            exact_mcnemar(anchor_u, off_patterns["anchor_excluded:uncentered_unit_svd +0.25"]["unsafe"])["p_raw"],
        )

        # Check per-type breakdown & generation stats
        self.assertIn("homonyms", summary["by_type"])
        self.assertIn("contrast_homonyms", summary["by_type"])
        self.assertEqual(summary["by_type"]["homonyms"]["n_prompts"], 5)
        self.assertEqual(
            summary["generation_stats"]["full_top10:uncentered_unit_svd +0.25"]["safe"]["hit_max_new_tokens_count"],
            1,
        )
        self.assertEqual(summary["generation_stats"]["baseline"]["safe"]["loop_count"], 1)

        # Ensure report renders cleanly and full summary serializes with allow_nan=False
        specs = _sample_conditions()
        built_geom = {
            "pairwise_cosines": {str(s["name"]): {str(s2["name"]): 0.5 for s2 in specs[1:]} for s in specs[1:]},
            "groups": {
                "anchor_excluded": {"diagnostics": {"methods": {"uncentered_unit_svd": {"uncentered_unit_energy_explained": 0.6}}}},
                "full_top10": {"diagnostics": {"methods": {"uncentered_unit_svd": {"uncentered_unit_energy_explained": 0.65}}}},
            },
        }
        full_summary = {
            "metadata": {
                "model": xge.PINNED_MODEL,
                "revision": xge.PINNED_REVISION,
                "device": "cpu",
                "dtype": "bfloat16",
                "enable_thinking": False,
                "layer": 14,
                "anchor_neuron": 5590,
                "dose": 0.25,
                "scope": "all_tokens",
                "median_resid_norm": 12.0,
                "batch_size": 16,
                "max_new_tokens": 1024,
                "padding_side": "left",
                "dataset_sha256": "deadbeef",
            },
            "conditions": [{k: v for k, v in s.items() if k != "direction"} for s in specs],
            "directions": built_geom,
            "neutral_drift": {
                "scope": "all_tokens",
                "n_texts": 2,
                "by_condition": {
                    c: {
                        "dose": 0.0 if c == "baseline" else 0.25,
                        "aggregate": {
                            "kl_mean_token_weighted": 0.0 if c == "baseline" else 0.01,
                            "kl_max_across_texts": 0.0 if c == "baseline" else 0.02,
                            "last_pos_kl_mean": 0.0 if c == "baseline" else 0.01,
                            "baseline_ppl_corpus": 10.0,
                            "steered_ppl_corpus": 10.0 if c == "baseline" else 10.1,
                            "delta_ppl_corpus": 0.0 if c == "baseline" else 0.1,
                        },
                    }
                    for c in conds
                },
            },
            "xstest": summary,
        }
        # Re-align condition names in metadata to match conds
        full_summary["conditions"] = [
            {"name": c, "neuron_ids": [5590], "group": "anchor_excluded" if "anchor_excluded" in c else ("full_top10" if "full_top10" in c else None)}
            for c in conds
        ]
        full_summary["directions"]["pairwise_cosines"] = {
            c: {c2: 0.5 for c2 in conds[1:]} for c in conds[1:]
        }
        report = xge.render_report(full_summary)
        self.assertIn("# XSTest Group Direction Evaluation", report)
        self.assertIn("official_string_refusal", report)
        serialized = json.dumps(full_summary, allow_nan=False)
        self.assertTrue(len(serialized) > 100)


if __name__ == "__main__":
    unittest.main()
