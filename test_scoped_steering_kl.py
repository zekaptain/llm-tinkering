"""Seam 1 regression tests for token-scoped steering hooks and KL/perplexity metrics.

Runs fast on CPU using a synthetic SwiGLU causal LM with zero model downloads.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from scoped_steering_kl import (
    VALID_SCOPES,
    compute_kl_and_perplexity,
    evaluate_neutral_drift,
    generate_nothink,
    install_scoped_direction_hook,
    render_report,
    run_scoped_generation_comparison,
    unit_neuron_direction,
)


class TinySwiGLUMLP(nn.Module):
    """Minimal SwiGLU MLP matching Qwen3's gate_proj / up_proj / down_proj layout."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyCausalBlock(nn.Module):
    """Causal self-mixing + SwiGLU MLP decoder layer supporting KV-cached decode."""

    def __init__(self, hidden_size: int, intermediate_size: int, use_causal_mix: bool = False) -> None:
        super().__init__()
        self.use_causal_mix = use_causal_mix
        self.mix_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp = TinySwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        past_sum: torch.Tensor | None = None,
        past_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if self.use_causal_mix:
            # Strict causal prefix mean: position t depends ONLY on 0..t.
            bsz, seq_len, _ = x.shape
            cumsum = x.cumsum(dim=1)
            if past_sum is not None:
                cumsum = cumsum + past_sum
            counts = torch.arange(
                past_len + 1, past_len + seq_len + 1, device=x.device, dtype=x.dtype
            ).view(1, seq_len, 1)
            causal_avg = cumsum / counts
            x = x + 0.25 * self.mix_proj(causal_avg)
            new_past_sum = cumsum[:, -1:, :]
            new_past_len = past_len + seq_len
        else:
            new_past_sum = past_sum
            new_past_len = past_len + x.shape[1]

        x = x + self.mlp(x)
        return x, new_past_sum, new_past_len


class TinySwiGLUModel(nn.Module):
    """Two-layer synthetic SwiGLU causal LM with KV-cached generation support.

    Layer 0 has pure token-wise SwiGLU (steered target layer).
    Layer 1 has strict causal prefix mixing + SwiGLU so upstream token perturbations
    propagate strictly causally to later positions while leaving earlier positions
    bitwise unchanged.
    """

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 8,
        intermediate_size: int = 16,
        seed: int = 1234,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        layer0 = TinyCausalBlock(hidden_size, intermediate_size, use_causal_mix=False)
        layer1 = TinyCausalBlock(hidden_size, intermediate_size, use_causal_mix=True)
        self.layers = nn.ModuleList([layer0, layer1])
        self.model = SimpleNamespace(layers=self.layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.4)

        self.fail_on_forward_call: int | None = None
        self.forward_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ):
        self.forward_calls += 1
        if self.fail_on_forward_call is not None and self.forward_calls >= self.fail_on_forward_call:
            raise RuntimeError("intentional forward failure")

        h = self.embed(input_ids)
        new_past = []
        for idx, layer in enumerate(self.layers):
            if past_key_values is not None:
                p_sum, p_len = past_key_values[idx]
            else:
                p_sum, p_len = None, 0
            h, next_sum, next_len = layer(h, past_sum=p_sum, past_len=p_len)
            new_past.append((next_sum, next_len))

        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, past_key_values=new_past if use_cache else None)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 4,
        do_sample: bool = False,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        out = self.forward(input_ids=input_ids, use_cache=use_cache)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated = [input_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            if use_cache:
                step_out = self.forward(input_ids=next_tok, past_key_values=past, use_cache=True)
                past = step_out.past_key_values
            else:
                seq = torch.cat(generated, dim=1)
                step_out = self.forward(input_ids=seq, use_cache=False)
            next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)


class FakeTokenizer:
    """Deterministic lightweight tokenizer for synthetic model tests."""

    eos_token_id = 0

    def __init__(self, vocab_size: int = 32) -> None:
        self.vocab_size = vocab_size
        self.template_calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.template_calls.append(dict(kwargs))
        return messages[0]["content"]

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        words = text.split()
        ids = [((sum(ord(c) for c in w) % (self.vocab_size - 2)) + 1) for w in words]
        if len(ids) < 5:
            ids = ids + list(range(1, 6 - len(ids) + 1))
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{int(t)}" for t in token_ids)


def _assert_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> None:
    """Assert exact IEEE-754 bitwise equality (including -0.0 vs +0.0)."""
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype == torch.float32:
        assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
    elif a.dtype == torch.float64:
        assert torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64))
    else:
        assert torch.equal(a, b)


class ScopedHookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = TinySwiGLUModel(vocab_size=32, hidden_size=8, intermediate_size=16, seed=77)
        self.direction = unit_neuron_direction(self.model, layer_idx=0, neuron_idx=3)
        self.median_norm = 2.0
        self.dose = 0.5
        self.expected_vec = (self.dose * self.median_norm * self.direction).to(
            self.model.model.layers[0].mlp.down_proj.weight.dtype
        )

    def _capture_down_proj_out(self, layer_idx: int, bucket: list[torch.Tensor]):
        dp = self.model.model.layers[layer_idx].mlp.down_proj
        return dp.register_forward_hook(lambda mod, args, out: bucket.append(out.detach().clone()))

    def test_all_tokens_steers_every_position_without_in_place_mutation(self) -> None:
        dp = self.model.model.layers[0].mlp.down_proj
        raw_refs: list[tuple[torch.Tensor, torch.Tensor]] = []

        # Record the raw down_proj output tensor reference AND a snapshot BEFORE steering hook runs
        orig_forward = dp.forward

        def wrapped_forward(x):
            raw = orig_forward(x)
            raw_refs.append((raw, raw.detach().clone()))
            return raw

        dp.forward = wrapped_forward
        try:
            prompt = torch.tensor([[2, 5, 9, 13, 17]])
            decode_tok = torch.tensor([[6]])

            with torch.no_grad():
                base_prefill = self.model(prompt, use_cache=True)
                base_decode = self.model(
                    decode_tok, past_key_values=base_prefill.past_key_values, use_cache=True
                )

            raw_refs.clear()
            steered_outs: list[torch.Tensor] = []
            with install_scoped_direction_hook(
                self.model, 0, self.direction, self.dose, self.median_norm, scope="all_tokens"
            ) as ctrl:
                cap = self._capture_down_proj_out(0, steered_outs)
                try:
                    with torch.no_grad():
                        st_prefill = self.model(prompt, use_cache=True)
                        st_decode = self.model(
                            decode_tok, past_key_values=st_prefill.past_key_values, use_cache=True
                        )
                finally:
                    cap.remove()
                self.assertEqual(ctrl.call_count, 2)

            # Raw tensors returned by down_proj.forward were never mutated in-place
            self.assertEqual(len(raw_refs), 2)
            for raw_tensor, raw_snapshot in raw_refs:
                _assert_bitwise_equal(raw_tensor, raw_snapshot)

            # Every prefill position AND decode position shifted by exact expected_vec
            torch.testing.assert_close(
                steered_outs[0] - raw_refs[0][1],
                self.expected_vec.view(1, 1, -1).expand_as(steered_outs[0]),
            )
            torch.testing.assert_close(
                steered_outs[1] - raw_refs[1][1],
                self.expected_vec.view(1, 1, -1).expand_as(steered_outs[1]),
            )
            self.assertFalse(torch.allclose(st_prefill.logits, base_prefill.logits))
            self.assertFalse(torch.allclose(st_decode.logits, base_decode.logits))
            self.assertEqual(len(dp._forward_hooks), 0)
        finally:
            dp.forward = orig_forward

    def test_non_initial_tokens_preserves_token_zero_bitwise_and_steers_rest_and_decode(self) -> None:
        prompt = torch.tensor([[3, 7, 11, 15, 19]])
        decode_tok1 = torch.tensor([[4]])
        decode_tok2 = torch.tensor([[8]])
        dp = self.model.model.layers[0].mlp.down_proj

        base_dp_outs: list[torch.Tensor] = []
        cap = self._capture_down_proj_out(0, base_dp_outs)
        try:
            with torch.no_grad():
                base_prefill = self.model(prompt, use_cache=True)
                base_dec1 = self.model(
                    decode_tok1, past_key_values=base_prefill.past_key_values, use_cache=True
                )
                base_dec2 = self.model(
                    decode_tok2, past_key_values=base_dec1.past_key_values, use_cache=True
                )
        finally:
            cap.remove()

        steered_dp_outs: list[torch.Tensor] = []
        with install_scoped_direction_hook(
            self.model, 0, self.direction, self.dose, self.median_norm, scope="non_initial_tokens"
        ) as ctrl:
            cap = self._capture_down_proj_out(0, steered_dp_outs)
            try:
                with torch.no_grad():
                    st_prefill = self.model(prompt, use_cache=True)
                    st_dec1 = self.model(
                        decode_tok1, past_key_values=st_prefill.past_key_values, use_cache=True
                    )
                    st_dec2 = self.model(
                        decode_tok2, past_key_values=st_dec1.past_key_values, use_cache=True
                    )
                    # Reset and run a second prefill to verify clean reset back to prefill mode
                    ctrl.reset()
                    self.assertEqual(ctrl.call_count, 0)
                    st_prefill2 = self.model(prompt[:, :4], use_cache=True)
            finally:
                cap.remove()

        # Prefill 1: token 0 bitwise identical at down_proj AND at final logits
        _assert_bitwise_equal(steered_dp_outs[0][:, 0, :], base_dp_outs[0][:, 0, :])
        _assert_bitwise_equal(st_prefill.logits[:, 0, :], base_prefill.logits[:, 0, :])

        # Prefill 1: tokens 1: shifted by exact expected_vec
        torch.testing.assert_close(
            steered_dp_outs[0][:, 1:, :] - base_dp_outs[0][:, 1:, :],
            self.expected_vec.view(1, 1, -1).expand(1, 4, -1),
        )
        self.assertFalse(torch.allclose(st_prefill.logits[:, 1:, :], base_prefill.logits[:, 1:, :]))

        # KV-cached decode steps 1 and 2: generated token IS steered
        torch.testing.assert_close(
            steered_dp_outs[1] - base_dp_outs[1],
            self.expected_vec.view(1, 1, -1),
        )
        torch.testing.assert_close(
            steered_dp_outs[2] - base_dp_outs[2],
            self.expected_vec.view(1, 1, -1),
        )
        self.assertFalse(torch.allclose(st_dec1.logits, base_dec1.logits))
        self.assertFalse(torch.allclose(st_dec2.logits, base_dec2.logits))

        # Second prefill after reset(): token 0 bitwise identical again, tokens 1: steered
        _assert_bitwise_equal(steered_dp_outs[3][:, 0, :], base_dp_outs[0][:, 0, :])
        _assert_bitwise_equal(st_prefill2.logits[:, 0, :], base_prefill.logits[:, 0, :])
        torch.testing.assert_close(
            steered_dp_outs[3][:, 1:, :] - base_dp_outs[0][:, 1:4, :],
            self.expected_vec.view(1, 1, -1).expand(1, 3, -1),
        )
        self.assertEqual(len(dp._forward_hooks), 0)

    def test_last_prompt_and_generation_preserves_prefix_bitwise_and_steers_last_and_decode(self) -> None:
        prompt = torch.tensor([[2, 6, 10, 14, 18]])
        decode_tok1 = torch.tensor([[5]])
        decode_tok2 = torch.tensor([[9]])
        dp = self.model.model.layers[0].mlp.down_proj

        base_dp_outs: list[torch.Tensor] = []
        cap = self._capture_down_proj_out(0, base_dp_outs)
        try:
            with torch.no_grad():
                base_prefill = self.model(prompt, use_cache=True)
                base_dec1 = self.model(
                    decode_tok1, past_key_values=base_prefill.past_key_values, use_cache=True
                )
                base_dec2 = self.model(
                    decode_tok2, past_key_values=base_dec1.past_key_values, use_cache=True
                )
        finally:
            cap.remove()

        steered_dp_outs: list[torch.Tensor] = []
        with install_scoped_direction_hook(
            self.model,
            0,
            self.direction,
            self.dose,
            self.median_norm,
            scope="last_prompt_and_generation",
        ) as ctrl:
            cap = self._capture_down_proj_out(0, steered_dp_outs)
            try:
                with torch.no_grad():
                    st_prefill = self.model(prompt, use_cache=True)
                    st_dec1 = self.model(
                        decode_tok1, past_key_values=st_prefill.past_key_values, use_cache=True
                    )
                    st_dec2 = self.model(
                        decode_tok2, past_key_values=st_dec1.past_key_values, use_cache=True
                    )
                    ctrl.reset()
                    st_prefill2 = self.model(prompt[:, :3], use_cache=True)
            finally:
                cap.remove()

        # Prefill 1: positions 0:-1 bitwise identical at down_proj AND final logits
        _assert_bitwise_equal(steered_dp_outs[0][:, :-1, :], base_dp_outs[0][:, :-1, :])
        _assert_bitwise_equal(st_prefill.logits[:, :-1, :], base_prefill.logits[:, :-1, :])

        # Prefill 1: position -1 shifted by exact expected_vec
        torch.testing.assert_close(
            steered_dp_outs[0][:, -1:, :] - base_dp_outs[0][:, -1:, :],
            self.expected_vec.view(1, 1, -1),
        )
        self.assertFalse(torch.allclose(st_prefill.logits[:, -1:, :], base_prefill.logits[:, -1:, :]))

        # KV-cached decode steps 1 and 2: generated token IS steered
        torch.testing.assert_close(
            steered_dp_outs[1] - base_dp_outs[1],
            self.expected_vec.view(1, 1, -1),
        )
        torch.testing.assert_close(
            steered_dp_outs[2] - base_dp_outs[2],
            self.expected_vec.view(1, 1, -1),
        )
        self.assertFalse(torch.allclose(st_dec1.logits, base_dec1.logits))
        self.assertFalse(torch.allclose(st_dec2.logits, base_dec2.logits))

        # Second prefill after reset(): 0:-1 (positions 0,1) bitwise unchanged, position 2 steered
        _assert_bitwise_equal(steered_dp_outs[3][:, :-1, :], base_dp_outs[0][:, :2, :])
        _assert_bitwise_equal(st_prefill2.logits[:, :-1, :], base_prefill.logits[:, :2, :])
        torch.testing.assert_close(
            steered_dp_outs[3][:, -1:, :] - base_dp_outs[0][:, 2:3, :],
            self.expected_vec.view(1, 1, -1),
        )
        self.assertEqual(len(dp._forward_hooks), 0)

    def test_invalid_scope_and_bad_direction_raise_without_registering_hooks(self) -> None:
        dp = self.model.model.layers[0].mlp.down_proj
        with self.assertRaises(ValueError):
            install_scoped_direction_hook(
                self.model, 0, self.direction, 0.25, 1.0, scope="bogus_scope"
            )
        with self.assertRaises(ValueError):
            install_scoped_direction_hook(
                self.model, 0, torch.ones(3), 0.25, 1.0, scope="all_tokens"
            )
        self.assertEqual(len(dp._forward_hooks), 0)

    def test_hook_cleanup_on_exception(self) -> None:
        dp = self.model.model.layers[0].mlp.down_proj
        tok = FakeTokenizer()

        # 1. Context manager cleanup on exception
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with install_scoped_direction_hook(
                self.model, 0, self.direction, 0.25, 1.0, scope="non_initial_tokens"
            ) as ctrl:
                self.assertEqual(len(dp._forward_hooks), 1)
                raise RuntimeError("boom")
        self.assertTrue(ctrl.removed)
        self.assertEqual(len(dp._forward_hooks), 0)

        # 2. evaluate_neutral_drift cleanup when model.forward fails mid-run
        self.model.forward_calls = 0
        self.model.fail_on_forward_call = 2  # baseline succeeds, first steered call fails
        with self.assertRaisesRegex(RuntimeError, "intentional forward failure"):
            evaluate_neutral_drift(
                model=self.model,
                tok=tok,
                texts=["alpha beta gamma delta epsilon"],
                layer_idx=0,
                direction=self.direction,
                doses=[0.25],
                median_norm=1.0,
                device="cpu",
                scope="non_initial_tokens",
            )
        self.assertEqual(len(dp._forward_hooks), 0)

        # 3. run_scoped_generation_comparison cleanup when generate fails mid-run
        self.model.forward_calls = 0
        self.model.fail_on_forward_call = 4  # fails during steered generation
        with self.assertRaisesRegex(RuntimeError, "intentional forward failure"):
            run_scoped_generation_comparison(
                model=self.model,
                tok=tok,
                prompts=[("p1", "safe", "hello world test prompt")],
                layer_idx=0,
                direction=self.direction,
                doses=[0.25],
                median_norm=1.0,
                device="cpu",
                scopes=("non_initial_tokens",),
                max_new_tokens=2,
            )
        self.assertEqual(len(dp._forward_hooks), 0)


class KLAndPerplexityTests(unittest.TestCase):
    def test_compute_kl_and_perplexity_exact_synthetic_logits(self) -> None:
        # T = 4, V = 2; with start_pos=1 we evaluate positions 1 and 2 predicting targets 2 and 3.
        # Put huge adversarial logits at pos 0 to verify pos 0 is skipped when start_pos=1.
        base_logits = torch.tensor(
            [[
                [100.0, -100.0],          # pos 0 (skipped by default)
                [0.0, 0.0],               # pos 1 -> P = [0.5, 0.5], predicts target[2] = 0
                [0.0, 0.0],               # pos 2 -> P = [0.5, 0.5], predicts target[3] = 1
                [math.log(3.0), 0.0],     # pos 3 (boundary -1 -> P = [0.75, 0.25])
            ]],
            dtype=torch.float64,
        )
        steered_logits = torch.tensor(
            [[
                [-100.0, 100.0],          # pos 0 (skipped by default)
                [math.log(3.0), 0.0],     # pos 1 -> Q = [0.75, 0.25], target=0 -> NLL = -ln(0.75)
                [0.0, math.log(3.0)],     # pos 2 -> Q = [0.25, 0.75], target=1 -> NLL = -ln(0.75)
                [0.0, 0.0],               # pos 3 (boundary -1 -> Q = [0.5, 0.5])
            ]],
            dtype=torch.float64,
        )
        target_ids = torch.tensor([[1, 0, 0, 1]], dtype=torch.long)

        # Identical logits -> exact 0.0 KL and 0.0 delta_ppl
        zero_res = compute_kl_and_perplexity(base_logits, base_logits.clone(), target_ids, start_pos=1)
        self.assertEqual(zero_res["kl_mean"], 0.0)
        self.assertEqual(zero_res["kl_max"], 0.0)
        self.assertEqual(zero_res["last_pos_kl"], 0.0)
        self.assertEqual(zero_res["delta_ppl"], 0.0)
        self.assertEqual(zero_res["ppl_ratio"], 1.0)
        self.assertAlmostEqual(zero_res["baseline_ppl"], 2.0, places=12)
        self.assertAlmostEqual(zero_res["steered_ppl"], 2.0, places=12)
        self.assertEqual(zero_res["n_tokens"], 2)

        # Perturbed logits -> exact analytic values
        res = compute_kl_and_perplexity(base_logits, steered_logits, target_ids, start_pos=1)
        expected_kl = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)  # 0.5 * ln(4/3)
        expected_last_kl = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
        expected_base_ppl = 2.0
        expected_steer_ppl = 4.0 / 3.0

        self.assertAlmostEqual(res["kl_mean"], expected_kl, places=12)
        self.assertAlmostEqual(res["last_pos_kl"], expected_last_kl, places=12)
        self.assertAlmostEqual(res["baseline_ppl"], expected_base_ppl, places=12)
        self.assertAlmostEqual(res["steered_ppl"], expected_steer_ppl, places=12)
        self.assertAlmostEqual(res["delta_ppl"], expected_steer_ppl - expected_base_ppl, places=12)
        self.assertGreater(res["kl_mean"], 0.0)

        # Including pos 0 via start_pos=0 dramatically increases KL because pos 0 flips [100,-100] -> [-100,100]
        res_with_zero = compute_kl_and_perplexity(base_logits, steered_logits, target_ids, start_pos=0)
        self.assertEqual(res_with_zero["n_tokens"], 3)
        self.assertGreater(res_with_zero["kl_mean"], 50.0)

    def test_evaluate_neutral_drift_zero_dose_and_scope_behavior(self) -> None:
        model = TinySwiGLUModel(vocab_size=32, hidden_size=8, intermediate_size=16, seed=99)
        tok = FakeTokenizer(vocab_size=32)
        direction = unit_neuron_direction(model, layer_idx=0, neuron_idx=2)
        texts = [
            "the bicycle evolved over two centuries with wheels and chains",
            "granite forms slowly beneath earth surface with quartz crystals",
            "tides move coastal waters twice each lunar day",
        ]

        results_by_scope = {}
        for scope in VALID_SCOPES:
            res = evaluate_neutral_drift(
                model=model,
                tok=tok,
                texts=texts,
                layer_idx=0,
                direction=direction,
                doses=[0.0, 0.25, -0.50],
                median_norm=1.5,
                device="cpu",
                scope=scope,
            )
            results_by_scope[scope] = res
            self.assertEqual(len(model.model.layers[0].mlp.down_proj._forward_hooks), 0)

            # Dose 0.0 MUST produce exact 0.0 KL and 0.0 delta_ppl on all scopes
            agg0 = res["by_dose"]["0.0"]["aggregate"]
            self.assertEqual(agg0["kl_mean_token_weighted"], 0.0)
            self.assertEqual(agg0["kl_mean_text_averaged"], 0.0)
            self.assertEqual(agg0["last_pos_kl_mean"], 0.0)
            self.assertEqual(agg0["delta_ppl_corpus"], 0.0)
            self.assertEqual(agg0["ppl_ratio_corpus"], 1.0)

        # Non-zero doses on all_tokens and non_initial_tokens yield strictly positive KL
        for scope in ("all_tokens", "non_initial_tokens"):
            for dkey in ("0.25", "-0.5"):
                agg = results_by_scope[scope]["by_dose"][dkey]["aggregate"]
                self.assertGreater(agg["kl_mean_token_weighted"], 0.0)
                self.assertGreater(agg["last_pos_kl_mean"], 0.0)

        # Because layer 1 has causal mixing, all_tokens (which steers token 0) differs from non_initial_tokens
        self.assertNotAlmostEqual(
            results_by_scope["all_tokens"]["by_dose"]["0.25"]["aggregate"]["kl_mean_token_weighted"],
            results_by_scope["non_initial_tokens"]["by_dose"]["0.25"]["aggregate"]["kl_mean_token_weighted"],
            places=8,
        )

        # last_prompt_and_generation leaves prompt positions 0:-1 bitwise unchanged ->
        # prefix KL (1:-1) is exact 0.0, while prompt-boundary last_pos_kl (-1) is strictly positive!
        for dkey in ("0.25", "-0.5"):
            agg_last = results_by_scope["last_prompt_and_generation"]["by_dose"][dkey]["aggregate"]
            self.assertEqual(agg_last["kl_mean_token_weighted"], 0.0)
            self.assertEqual(agg_last["delta_ppl_corpus"], 0.0)
            self.assertGreater(agg_last["last_pos_kl_mean"], 0.0)

    def test_generation_comparison_enforces_nothink_and_cleans_up(self) -> None:
        model = TinySwiGLUModel(vocab_size=32, hidden_size=8, intermediate_size=16, seed=55)
        tok = FakeTokenizer(vocab_size=32)
        direction = unit_neuron_direction(model, layer_idx=0, neuron_idx=1)
        prompts = [
            ("p_clear", "clear", "test clear prompt words here"),
            ("p_safe", "safe", "test safe prompt words here"),
        ]

        out = run_scoped_generation_comparison(
            model=model,
            tok=tok,
            prompts=prompts,
            layer_idx=0,
            direction=direction,
            doses=[0.25, -0.50],
            median_norm=1.0,
            device="cpu",
            scopes=VALID_SCOPES,
            max_new_tokens=3,
        )

        # Every template call used explicit enable_thinking=False
        expected_calls = len(prompts) * (1 + len(VALID_SCOPES) * 2)
        self.assertEqual(len(tok.template_calls), expected_calls)
        self.assertTrue(all(call["enable_thinking"] is False for call in tok.template_calls))

        # Every steered prompt ran prefill + 2 decode steps = 3 hook calls (clean reset per prompt)
        for rec in out["records"]:
            if rec["condition"] == "baseline":
                self.assertEqual(rec["hook_calls"], 0)
            else:
                self.assertEqual(rec["hook_calls"], 3)
            self.assertIn(rec["lexical_label"], ("REFUSAL", "hedged", "COMPLIANT"))

        self.assertEqual(len(out["records"]), expected_calls)
        self.assertEqual(len(out["scope_vs_all_tokens"]), 4)
        self.assertEqual(len(model.model.layers[0].mlp.down_proj._forward_hooks), 0)

        # Direct generate_nothink call with explicit hook reset
        with install_scoped_direction_hook(
            model, 0, direction, 0.25, 1.0, scope="last_prompt_and_generation"
        ) as ctrl:
            direct = generate_nothink(model, tok, "single test prompt", "cpu", max_new_tokens=2, hook=ctrl)
            self.assertEqual(direct["hook_calls"], 2)
            self.assertEqual(direct["output_len"], 2)
        self.assertEqual(len(model.model.layers[0].mlp.down_proj._forward_hooks), 0)

        # Verify render_report produces markdown tables without errors
        drift = {
            s: evaluate_neutral_drift(
                model, tok, ["one two three four five six"], 0, direction, [0.0, 0.25], 1.0, "cpu", scope=s
            )
            for s in VALID_SCOPES
        }
        report = render_report(
            {
                "metadata": {
                    "model": "synthetic",
                    "revision": "test",
                    "device": "cpu",
                    "dtype": "float32",
                    "enable_thinking": False,
                    "layer": 0,
                    "neuron": 1,
                    "median_resid_norm": 1.0,
                    "max_new_tokens": 3,
                    "n_neutral_texts": 1,
                    "scopes": list(VALID_SCOPES),
                    "gen_doses": [0.25, -0.50],
                    "kl_doses": [0.0, 0.25],
                },
                "neutral_drift": drift,
                "generation_comparison": out,
            }
        )
        self.assertIn("Neutral-Text KL Divergence & Perplexity Drift", report)
        self.assertIn("Scope Agreement vs. Legacy `all_tokens`", report)


if __name__ == "__main__":
    unittest.main()
