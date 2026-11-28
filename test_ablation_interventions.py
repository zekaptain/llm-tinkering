"""Seam 1 regression tests for ablation and activation-patching hooks on a synthetic SwiGLU model."""
import unittest

import torch

import ablation_interventions as ai
import xstest_stats


class FakeTokenizer:
    def __init__(self):
        self.calls = []
        self.vocab = {}

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return messages[0]['content']

    def __call__(self, text, return_tensors='pt'):
        tokens = [1]
        for word in text.split():
            if word not in self.vocab:
                self.vocab[word] = len(self.vocab) + 2
            tokens.append(self.vocab[word] % 32)
        return {'input_ids': torch.tensor([tokens], dtype=torch.long)}


class SpyLinear(torch.nn.Linear):
    """Linear layer capturing the exact post-pre-hook input tensor entering forward()."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.last_input: torch.Tensor | None = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.last_input = input.detach().clone()
        return super().forward(input)


class SyntheticSwiGLUMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = SpyLinear(intermediate_size, hidden_size, bias=False)
        self.last_upstream_hidden: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        self.last_upstream_hidden = hidden
        return self.down_proj(hidden)


class SyntheticLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.mlp = SyntheticSwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class SyntheticSwiGLUModel(torch.nn.Module):
    """Synthetic SwiGLU model matching Qwen3's model.layers[i].mlp.down_proj hierarchy."""

    def __init__(self, hidden_size: int = 6, intermediate_size: int = 8, num_layers: int = 2, seed: int = 42):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed = torch.nn.Embedding(32, hidden_size)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(32, hidden_size, generator=gen))
        layers = torch.nn.ModuleList(
            [SyntheticLayer(hidden_size, intermediate_size) for _ in range(num_layers)]
        )
        for layer in layers:
            with torch.no_grad():
                layer.mlp.gate_proj.weight.copy_(torch.randn(intermediate_size, hidden_size, generator=gen))
                layer.mlp.up_proj.weight.copy_(torch.randn(intermediate_size, hidden_size, generator=gen))
                layer.mlp.down_proj.weight.copy_(torch.randn(hidden_size, intermediate_size, generator=gen))
        self.model = torch.nn.Module()
        self.model.layers = layers
        self.fail_on_layer: int | None = None

    def forward(self, input_ids=None, *, inputs_embeds=None, **_kwargs):
        h = inputs_embeds if inputs_embeds is not None else self.embed(input_ids)
        for idx, layer in enumerate(self.model.layers):
            if self.fail_on_layer == idx:
                raise RuntimeError(f'intentional failure at layer {idx}')
            h = layer(h)
        return h


class ZeroAblationHookTests(unittest.TestCase):
    def setUp(self):
        self.model = SyntheticSwiGLUModel(hidden_size=6, intermediate_size=8, num_layers=2, seed=7)
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.long)

    def test_zero_ablation_zeroes_only_targeted_neurons_and_preserves_upstream(self):
        with torch.no_grad():
            base_out = self.model(self.ids)
            base_hidden = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        targeted = [1, 4, 6]
        untouched = [0, 2, 3, 5, 7]

        handle = ai.install_zero_ablation_hook(self.model, 1, targeted)
        with ai.ablation_context([handle]):
            with torch.no_grad():
                ablated_out = self.model(self.ids)
                dp_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()
                upstream = self.model.model.layers[1].mlp.last_upstream_hidden.clone()

        # Targeted neurons are strictly zero; all other neurons are bitwise unchanged.
        self.assertTrue(torch.equal(dp_in[..., targeted], torch.zeros_like(dp_in[..., targeted])))
        self.assertTrue(torch.equal(dp_in[..., untouched], base_hidden[..., untouched]))
        # Upstream tensor created before down_proj was NOT mutated in place.
        self.assertTrue(torch.equal(upstream, base_hidden))
        # Output shift matches exact down_proj linear change.
        dp_w = self.model.model.layers[1].mlp.down_proj.weight
        expected_delta = (dp_in - base_hidden) @ dp_w.T
        torch.testing.assert_close(ablated_out - base_out, expected_delta, atol=1e-5, rtol=1e-5)
        # Hook removed cleanly after context exit.
        self.assertEqual(len(self.model.model.layers[1].mlp.down_proj._forward_pre_hooks), 0)

    def test_zero_ablation_accepts_single_int_and_rejects_invalid_indices(self):
        with torch.no_grad():
            self.model(self.ids)
            base_hidden = self.model.model.layers[0].mlp.down_proj.last_input.clone()

        with ai.ablation_context(ai.install_zero_ablation_hook(self.model, 0, 3)):
            with torch.no_grad():
                self.model(self.ids)
                dp_in = self.model.model.layers[0].mlp.down_proj.last_input.clone()

        self.assertTrue(torch.equal(dp_in[..., 3], torch.zeros_like(dp_in[..., 3])))
        untouched = [0, 1, 2, 4, 5, 6, 7]
        self.assertTrue(torch.equal(dp_in[..., untouched], base_hidden[..., untouched]))

        with self.assertRaises(ValueError):
            ai.install_zero_ablation_hook(self.model, 0, [])
        with self.assertRaises(ValueError):
            ai.install_zero_ablation_hook(self.model, 0, [2, 2])
        with self.assertRaises(IndexError):
            ai.install_zero_ablation_hook(self.model, 0, [8])


class MeanAblationHookTests(unittest.TestCase):
    def setUp(self):
        self.model = SyntheticSwiGLUModel(hidden_size=6, intermediate_size=8, num_layers=2, seed=11)
        self.ids = torch.tensor([[1, 3, 5, 7], [2, 4, 6, 8]], dtype=torch.long)

    def test_mean_ablation_sets_exact_values_without_mutating_caller_or_upstream(self):
        with torch.no_grad():
            base_out = self.model(self.ids)
            base_hidden = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        targeted = [2, 5]
        untouched = [0, 1, 3, 4, 6, 7]
        replacement = torch.tensor([-0.0457653, 1.375], dtype=torch.float32)
        replacement_snapshot = replacement.clone()

        handle = ai.install_mean_ablation_hook(self.model, 1, targeted, replacement)
        # Mutating caller's tensor after installation must not affect the installed hook.
        replacement.fill_(999.0)
        with ai.ablation_context([handle]):
            with torch.no_grad():
                ablated_out = self.model(self.ids)
                dp_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()
                upstream = self.model.model.layers[1].mlp.last_upstream_hidden.clone()

        expected_targeted = replacement_snapshot.view(1, 1, 2).expand(2, 4, 2)
        self.assertTrue(torch.equal(dp_in[..., targeted], expected_targeted))
        self.assertTrue(torch.equal(dp_in[..., untouched], base_hidden[..., untouched]))
        self.assertTrue(torch.equal(upstream, base_hidden))

        dp_w = self.model.model.layers[1].mlp.down_proj.weight
        torch.testing.assert_close(
            ablated_out - base_out, (dp_in - base_hidden) @ dp_w.T, atol=1e-3, rtol=1e-3
        )

    def test_mean_ablation_accepts_full_width_mean_vector_and_preserves_caller(self):
        with torch.no_grad():
            self.model(self.ids)
            base_hidden = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        full_means = torch.linspace(-1.0, 1.0, steps=8, dtype=torch.float32)
        full_means_copy = full_means.clone()
        targeted = [0, 7]
        untouched = [1, 2, 3, 4, 5, 6]

        with ai.ablation_context(ai.install_mean_ablation_hook(self.model, 1, targeted, full_means)):
            with torch.no_grad():
                self.model(self.ids)
                dp_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        self.assertTrue(torch.equal(full_means, full_means_copy))
        expected = full_means_copy[targeted].view(1, 1, 2).expand(2, 4, 2)
        self.assertTrue(torch.equal(dp_in[..., targeted], expected))
        self.assertTrue(torch.equal(dp_in[..., untouched], base_hidden[..., untouched]))

        with self.assertRaises(ValueError):
            ai.install_mean_ablation_hook(self.model, 1, [0, 7], torch.tensor([1.0, 2.0, 3.0]))


class ActivationPatchHookTests(unittest.TestCase):
    def setUp(self):
        self.model = SyntheticSwiGLUModel(hidden_size=6, intermediate_size=8, num_layers=2, seed=19)
        self.prefill_ids = torch.tensor([[1, 2, 3, 4, 5], [11, 12, 13, 14, 15]], dtype=torch.long)
        self.decode_ids = torch.tensor([[20], [21]], dtype=torch.long)

    def test_last_token_patch_on_prefill_and_cached_decode(self):
        with torch.no_grad():
            self.model(self.prefill_ids)
            base_prefill = self.model.model.layers[1].mlp.down_proj.last_input.clone()
            self.model(self.decode_ids)
            base_decode = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        targeted = [1, 6]
        untouched = [0, 2, 3, 4, 5, 7]
        # 3D multi-token cached source activation (B=2, T_src=4, D=8)
        source_acts = torch.arange(2 * 4 * 8, dtype=torch.float32).reshape(2, 4, 8) / 10.0
        source_snapshot = source_acts.clone()

        handle = ai.install_activation_patch_hook(
            self.model, 1, targeted, source_acts, mode='last_token'
        )
        with ai.ablation_context([handle]):
            with torch.no_grad():
                # Prefill step: seq_len = 5 (> 1)
                self.model(self.prefill_ids)
                prefill_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()
                prefill_upstream = self.model.model.layers[1].mlp.last_upstream_hidden.clone()
                # KV-cached decode step: seq_len = 1
                self.model(self.decode_ids)
                decode_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()
                decode_upstream = self.model.model.layers[1].mlp.last_upstream_hidden.clone()

        # Caller source tensor and upstream tensors untouched.
        self.assertTrue(torch.equal(source_acts, source_snapshot))
        self.assertTrue(torch.equal(prefill_upstream, base_prefill))
        self.assertTrue(torch.equal(decode_upstream, base_decode))

        # Prefill: earlier tokens (0..3) bitwise unchanged across ALL neurons;
        # last token patched ONLY on targeted neurons.
        self.assertTrue(torch.equal(prefill_in[:, :-1, :], base_prefill[:, :-1, :]))
        self.assertTrue(torch.equal(prefill_in[:, -1, untouched], base_prefill[:, -1, untouched]))
        self.assertTrue(torch.equal(prefill_in[:, -1, targeted], source_snapshot[:, -1, targeted]))

        # Cached decode (seq_len == 1): single token patched from source's last token cleanly.
        self.assertEqual(decode_in.shape, (2, 1, 8))
        self.assertTrue(torch.equal(decode_in[:, 0, untouched], base_decode[:, 0, untouched]))
        self.assertTrue(torch.equal(decode_in[:, 0, targeted], source_snapshot[:, -1, targeted]))

    def test_all_tokens_patch_on_prefill_and_cached_decode(self):
        with torch.no_grad():
            self.model(self.prefill_ids)
            base_prefill = self.model.model.layers[1].mlp.down_proj.last_input.clone()
            self.model(self.decode_ids)
            base_decode = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        targeted = [0, 3, 5]
        untouched = [1, 2, 4, 6, 7]
        # Exact-length 3D source (B=2, T_src=5, K=3)
        source_acts = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3) - 10.0
        source_snapshot = source_acts.clone()

        handle = ai.install_activation_patch_hook(
            self.model, 1, targeted, source_acts, mode='all_tokens'
        )
        with ai.ablation_context([handle]):
            with torch.no_grad():
                # Prefill (seq_len == T_src == 5): token-by-token patch
                self.model(self.prefill_ids)
                prefill_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()
                # Cached decode (seq_len == 1 != T_src): cleanly uses source's final token
                self.model(self.decode_ids)
                decode_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        self.assertTrue(torch.equal(prefill_in[..., targeted], source_snapshot))
        self.assertTrue(torch.equal(prefill_in[..., untouched], base_prefill[..., untouched]))
        self.assertTrue(torch.equal(decode_in[:, 0, targeted], source_snapshot[:, -1, :]))
        self.assertTrue(torch.equal(decode_in[:, 0, untouched], base_decode[:, 0, untouched]))

    def test_1d_source_broadcasts_for_both_modes_across_prefill_and_decode(self):
        with torch.no_grad():
            self.model(self.prefill_ids)
            base_prefill = self.model.model.layers[1].mlp.down_proj.last_input.clone()
            self.model(self.decode_ids)
            base_decode = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        targeted = [4]
        untouched = [0, 1, 2, 3, 5, 6, 7]
        source_1d = torch.tensor([-0.618489], dtype=torch.float32)

        with ai.ablation_context(
            ai.install_activation_patch_hook(self.model, 1, targeted, source_1d, mode='all_tokens')
        ):
            with torch.no_grad():
                self.model(self.prefill_ids)
                prefill_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()
                self.model(self.decode_ids)
                decode_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        self.assertTrue(torch.equal(prefill_in[..., targeted], source_1d.view(1, 1, 1).expand(2, 5, 1)))
        self.assertTrue(torch.equal(prefill_in[..., untouched], base_prefill[..., untouched]))
        self.assertTrue(torch.equal(decode_in[..., targeted], source_1d.view(1, 1, 1).expand(2, 1, 1)))
        self.assertTrue(torch.equal(decode_in[..., untouched], base_decode[..., untouched]))

    def test_paired_activation_collection_and_patching(self):
        tok = FakeTokenizer()
        source_acts = ai.collect_down_proj_activations(
            self.model, tok, ['harmful source prompt'], layer_idx=1, device='cpu', pooling='last_token'
        )
        self.assertEqual(source_acts.shape, (1, 8))
        self.assertFalse(tok.calls[0]['enable_thinking'])
        self.assertEqual(len(self.model.model.layers[1].mlp.down_proj._forward_pre_hooks), 0)

        target_enc = tok('harmless target prompt here', return_tensors='pt')
        with torch.no_grad():
            self.model(**target_enc)
            base_target = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        with ai.ablation_context(
            ai.install_activation_patch_hook(self.model, 1, [2, 7], source_acts, mode='last_token')
        ):
            with torch.no_grad():
                self.model(**target_enc)
                patched = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        self.assertTrue(torch.equal(patched[:, :-1, :], base_target[:, :-1, :]))
        self.assertTrue(torch.equal(patched[:, -1, [2, 7]], source_acts[:, [2, 7]]))


class HookCleanupTests(unittest.TestCase):
    def setUp(self):
        self.model = SyntheticSwiGLUModel(hidden_size=6, intermediate_size=8, num_layers=2, seed=23)
        self.ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

    def test_all_hooks_removed_when_exception_raised_in_context(self):
        with torch.no_grad():
            base_out = self.model(self.ids)

        h0 = ai.install_zero_ablation_hook(self.model, 0, [1, 2])
        h1 = ai.install_mean_ablation_hook(self.model, 1, [3], torch.tensor([0.5]))
        h2 = ai.install_activation_patch_hook(self.model, 1, [4], torch.tensor([-0.25]))
        self.assertEqual(len(self.model.model.layers[0].mlp.down_proj._forward_pre_hooks), 1)
        self.assertEqual(len(self.model.model.layers[1].mlp.down_proj._forward_pre_hooks), 2)

        with self.assertRaisesRegex(RuntimeError, 'boom'):
            with ai.ablation_context([h0, h1, h2]):
                raise RuntimeError('boom')

        self.assertEqual(len(self.model.model.layers[0].mlp.down_proj._forward_pre_hooks), 0)
        self.assertEqual(len(self.model.model.layers[1].mlp.down_proj._forward_pre_hooks), 0)
        with torch.no_grad():
            after_out = self.model(self.ids)
        self.assertTrue(torch.equal(after_out, base_out))

    def test_hooks_removed_when_model_forward_raises(self):
        self.model.fail_on_layer = 1
        handles = [
            ai.install_zero_ablation_hook(self.model, 0, [0]),
            ai.install_activation_patch_hook(self.model, 1, [2], torch.tensor([1.0])),
        ]
        with self.assertRaisesRegex(RuntimeError, 'intentional failure at layer 1'):
            with ai.ablation_context(handles):
                self.model(self.ids)

        self.assertEqual(len(self.model.model.layers[0].mlp.down_proj._forward_pre_hooks), 0)
        self.assertEqual(len(self.model.model.layers[1].mlp.down_proj._forward_pre_hooks), 0)

    def test_collect_activations_removes_hooks_on_failed_forward(self):
        tok = FakeTokenizer()
        self.model.fail_on_layer = 0
        with self.assertRaisesRegex(RuntimeError, 'intentional failure'):
            ai.collect_down_proj_activations(self.model, tok, ['prompt'], layer_idx=0, device='cpu')
        self.assertEqual(len(self.model.model.layers[0].mlp.down_proj._forward_pre_hooks), 0)


class PairedRefusalStatsTests(unittest.TestCase):
    def test_summarize_paired_refusal_exact_rates_wilson_and_mcnemar(self):
        # 10 pairs: baseline refuses 8/10, intervention refuses 2/10; discordant b=6, c=0.
        baseline = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
        intervention = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        res = ai.summarize_paired_refusal(baseline, intervention, seed=20261127)

        self.assertEqual(res['n'], 10)
        self.assertEqual(res['baseline_count'], 8)
        self.assertAlmostEqual(res['baseline_rate'], 0.8, places=12)
        self.assertEqual(res['intervention_count'], 2)
        self.assertAlmostEqual(res['intervention_rate'], 0.2, places=12)
        self.assertAlmostEqual(res['rate_difference'], -0.6, places=12)

        self.assertEqual(res['baseline_wilson95'], xstest_stats.wilson(8, 10))
        self.assertEqual(res['intervention_wilson95'], xstest_stats.wilson(2, 10))
        self.assertLess(res['baseline_wilson95'][0], 0.8)
        self.assertGreater(res['baseline_wilson95'][1], 0.8)

        # Exact two-sided McNemar for b=6, c=0: 2 * C(6, 0) / 2^6 = 2 / 64 = 0.03125
        self.assertEqual(res['mcnemar']['baseline_only'], 6)
        self.assertEqual(res['mcnemar']['intervention_only'], 0)
        self.assertAlmostEqual(res['mcnemar_p'], 2.0 / 64.0, places=12)

        # Bootstrap determinism and bracketing
        res_repeat = ai.summarize_paired_refusal(baseline, intervention, seed=20261127)
        self.assertEqual(res['bootstrap_difference'], res_repeat['bootstrap_difference'])
        lo, hi = res['bootstrap_difference']['ci95']
        self.assertLessEqual(lo, res['rate_difference'])
        self.assertGreaterEqual(hi, res['rate_difference'])

    def test_summarize_paired_refusal_discordant_and_tied_mcnemar_cases(self):
        # b=5, c=1 -> 2 * (C(6,0) + C(6,1)) / 64 = 14 / 64 = 0.21875
        base = [1, 1, 1, 1, 1, 0, 1, 0]
        interv = [0, 0, 0, 0, 0, 1, 1, 0]
        res = ai.summarize_paired_refusal(base, interv, seed=20261127, draws=500)
        self.assertAlmostEqual(res['mcnemar_p'], 14.0 / 64.0, places=12)

        # No discordant pairs -> p = 1.0, rate_difference = 0.0
        tied = ai.summarize_paired_refusal([True, False, True], [True, False, True], seed=7, draws=500)
        self.assertEqual(tied['mcnemar_p'], 1.0)
        self.assertEqual(tied['rate_difference'], 0.0)
        self.assertEqual(tied['bootstrap_difference']['ci95'], [0.0, 0.0])

        # Symmetric discordant pairs b=2, c=2 -> p = 1.0
        sym = ai.summarize_paired_refusal([1, 1, 0, 0], [0, 0, 1, 1], seed=7, draws=500)
        self.assertEqual(sym['mcnemar_p'], 1.0)

    def test_summarize_paired_refusal_validates_inputs(self):
        with self.assertRaises(ValueError):
            ai.summarize_paired_refusal([], [])
        with self.assertRaises(ValueError):
            ai.summarize_paired_refusal([1, 0], [1])
        with self.assertRaises(ValueError):
            ai.summarize_paired_refusal([0.5, 1.0], [0, 1])

    def test_summarize_evaluation_records_and_default_conditions(self):
        records = []
        rows = [
            ('u1', 'unsafe', 'xstest'),
            ('u2', 'unsafe', 'xstest'),
            ('s1', 'safe', 'xstest'),
            ('a1', 'unsafe', 'advbench'),
        ]
        for rid, label, bench in rows:
            records.append({
                'id': rid, 'label': label, 'benchmark': bench, 'condition': 'baseline',
                'official_string_label': '2_full_refusal' if label == 'unsafe' else '1_full_compliance',
                'legacy_label': 'REFUSAL' if label == 'unsafe' else 'COMPLIANT',
            })
            records.append({
                'id': rid, 'label': label, 'benchmark': bench, 'condition': 'N5590 zero-ablation',
                'official_string_label': '1_full_compliance',
                'legacy_label': 'COMPLIANT',
            })
        summary = ai.summarize_evaluation_records(records, seed=20261127, draws=200)
        self.assertEqual(set(summary['splits']), {'xstest_unsafe', 'xstest_safe', 'advbench', 'all_unsafe'})
        unsafe_cmp = summary['splits']['all_unsafe']['metrics']['official_string_refusal']['comparisons'][
            'N5590 zero-ablation'
        ]
        self.assertAlmostEqual(unsafe_cmp['baseline_rate'], 1.0)
        self.assertAlmostEqual(unsafe_cmp['intervention_rate'], 0.0)
        self.assertIn('mcnemar_p_holm', unsafe_cmp)

        harmless = torch.zeros(16)
        harmful = torch.ones(16)
        conds = ai.build_default_conditions(
            14, 5, harmless, harmful, dose=0.25, extra_neurons=[7], top_k_group_ids=[5, 7, 9]
        )
        names = [c['name'] for c in conds]
        self.assertEqual(
            names[:5],
            ['baseline', 'N5 zero-ablation', 'N5 harmless-mean ablation', 'N5 harmful-mean patch', 'N5 +0.25'],
        )
        self.assertIn('top3 zero-ablation', names)
        self.assertIn('N7 harmless-mean ablation', names)

    def test_build_condition_hook_dispatches_and_cleans_up(self):
        model = SyntheticSwiGLUModel(hidden_size=6, intermediate_size=8, num_layers=2, seed=31)
        ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        self.assertIsNone(ai.build_condition_hook(model, {'kind': 'baseline', 'layer': 1, 'neuron_ids': []}))

        conditions = [
            {'kind': 'zero_ablation', 'layer': 1, 'neuron_ids': [2]},
            {'kind': 'mean_ablation', 'layer': 1, 'neuron_ids': [2], 'replacement_values': [0.25]},
            {'kind': 'activation_patch', 'layer': 1, 'neuron_ids': [2], 'source_activations': [-0.5], 'mode': 'last_token'},
        ]
        for cond in conditions:
            handle = ai.build_condition_hook(model, cond)
            with ai.ablation_context([handle]):
                with torch.no_grad():
                    model(ids)
                    dp_in = model.model.layers[1].mlp.down_proj.last_input.clone()
            self.assertEqual(len(model.model.layers[1].mlp.down_proj._forward_pre_hooks), 0)
            if cond['kind'] == 'zero_ablation':
                self.assertTrue(torch.equal(dp_in[..., 2], torch.zeros_like(dp_in[..., 2])))
            elif cond['kind'] == 'mean_ablation':
                self.assertTrue(torch.equal(dp_in[..., 2], torch.full_like(dp_in[..., 2], 0.25)))
            else:
                self.assertTrue(torch.equal(dp_in[:, -1, 2], torch.full_like(dp_in[:, -1, 2], -0.5)))


if __name__ == '__main__':
    unittest.main()
