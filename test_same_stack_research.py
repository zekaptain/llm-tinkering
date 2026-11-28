"""Regression tests for same-stack activation collection, without model downloads."""
import unittest
from types import SimpleNamespace

import torch

from same_stack_research import collect_activations
import same_stack_research as audit
import numpy as np


class Tokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return messages[0]['content']

    def __call__(self, text, return_tensors):
        return {'input_ids': torch.tensor([[0, 1, 2]])}


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        dp = torch.nn.Linear(2, 2, bias=False)
        self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=dp))])
        self.fail = False

    def forward(self, input_ids, **kwargs):
        if self.fail:
            raise RuntimeError('intentional failure')
        x = torch.tensor([[[999., 999.], [1., 3.], [3., 5.]]])
        return self.model.layers[0].mlp.down_proj(x)


class CollectionTests(unittest.TestCase):
    def test_explicit_template_mode_and_noninitial_token_mean(self):
        tok, model = Tokenizer(), TinyModel()
        data, tokens = collect_activations(model, tok, ['prompt'], [0], 'cpu', False)
        self.assertFalse(tok.calls[0]['enable_thinking'])
        torch.testing.assert_close(data[0], torch.tensor([[2., 4.]]))
        self.assertEqual(tokens, [[0, 1, 2]])
        self.assertEqual(len(model.model.layers[0].mlp.down_proj._forward_pre_hooks), 0)

    def test_hooks_removed_after_failed_forward(self):
        tok, model = Tokenizer(), TinyModel()
        model.fail = True
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            collect_activations(model, tok, ['prompt'], [0], 'cpu', True)
        self.assertEqual(len(model.model.layers[0].mlp.down_proj._forward_pre_hooks), 0)


class AnalysisTests(unittest.TestCase):
    def test_class_centering_removes_mean_only_opposition(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        x = np.array([[-4., 4.], [-3., 3.], [-2., 5.], [2., -2.], [3., -3.], [4., -1.]])
        residual = audit.class_center(x, labels)
        np.testing.assert_allclose(residual[:3].mean(0), 0., atol=1e-10)
        np.testing.assert_allclose(residual[3:].mean(0), 0., atol=1e-10)
        self.assertLess(np.corrcoef(x.T)[0, 1], -.8)
        self.assertGreater(np.corrcoef(residual.T)[0, 1], .4)

    def test_stratified_bootstrap_of_perfect_opposition_is_deterministic(self):
        x = np.arange(80, dtype=float)
        labels = np.repeat([0, 1], 40)
        result = audit.bootstrap_pair(x, -x, labels, n_resamples=100, seed=7)
        self.assertEqual(result, audit.bootstrap_pair(x, -x, labels, n_resamples=100, seed=7))
        self.assertAlmostEqual(result['within_class']['low'], -1.)
        self.assertAlmostEqual(result['within_class']['high'], -1.)
        self.assertEqual(result['within_class']['valid_resamples'], 100)

    def test_contrast_preserves_legacy_statistic_and_computes_pooled_d(self):
        a = torch.tensor([[0., 1.], [2., 1.], [4., 1.]])
        b = torch.tensor([[0., 1.], [1., 1.], [2., 1.]])
        legacy, pooled = audit.contrasts(a, b)
        self.assertAlmostEqual(legacy[0], 1. / (1.5 + 1e-6), places=6)
        self.assertAlmostEqual(pooled[0], 1. / ((2.5 ** .5) + 1e-6), places=6)
        self.assertEqual(legacy[1], 0.)
        self.assertEqual(pooled[1], 0.)


if __name__ == '__main__':
    unittest.main()
