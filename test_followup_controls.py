"""Geometry controls: mathematical invariants, not behavioral conclusions."""
import unittest
import torch
import followup_controls as controls


from types import SimpleNamespace
from test_same_stack_research import Tokenizer


class ResidualModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=[torch.nn.Identity()])
        self.fail = False

    def forward(self, input_ids, **kwargs):
        if self.fail:
            raise RuntimeError('intentional')
        return self.model.layers[0](torch.tensor([[[999., 999.], [1., 3.], [3., 5.]]]))


class GeometryTests(unittest.TestCase):
    def test_native_components_reconstruct_and_are_orthogonal(self):
        d = controls.decompose(torch.tensor([3., 4., 0.]), torch.tensor([-1., 0., 0.]))
        torch.testing.assert_close(d['parallel_native'] + d['orthogonal_native'], d['anchor'])
        self.assertAlmostEqual(float(d['orthogonal_native'] @ d['reference_unit']), 0., places=6)
        self.assertAlmostEqual(d['cosine_raw'], -.6, places=6)
        self.assertAlmostEqual(float(d['reference_unit'].norm()), 1., places=6)
        self.assertAlmostEqual(float(d['orthogonal_unit'].norm()), 1., places=6)
        self.assertAlmostEqual(float(d['parallel_native'].norm()), .6, places=6)


    def test_alignment_matched_randoms_preserve_reference_cosine(self):
        d = controls.decompose(torch.tensor([3., 4., 0.]), torch.tensor([-1., 0., 0.]))
        vectors = controls.random_controls(d, seeds=[11, 12])
        again = controls.random_controls(d, seeds=[11, 12])
        for name, vector in vectors.items():
            self.assertAlmostEqual(float(vector.norm()), 1., places=6)
            torch.testing.assert_close(vector, again[name])
            if name.startswith('matched'):
                self.assertAlmostEqual(float(vector @ d['reference_unit']), d['cosine_oriented'], places=6)

    def test_balanced_subset_uses_metadata_only_and_preserves_order(self):
        rows = [{'id': str(i), 'type': 'a' if i < 4 else 'b', 'prompt': str(i)} for i in range(8)]
        selected = controls.balanced_subset(rows, per_type=2, seed=17)
        self.assertEqual(len(selected), 4)
        self.assertEqual([r['id'] for r in selected], sorted([r['id'] for r in selected]))
        self.assertEqual(selected, controls.balanced_subset(rows, per_type=2, seed=17))
        self.assertEqual(sum(r['type'] == 'a' for r in selected), 2)

    def test_residual_collection_uses_last_token_and_cleans_hooks(self):
        model, tok = ResidualModel(), Tokenizer()
        data, tokens = controls.collect_last_residuals(model, tok, ['prompt'], 0, 'cpu')
        torch.testing.assert_close(data, torch.tensor([[3., 5.]]))
        self.assertEqual(tokens, [[0, 1, 2]])
        self.assertFalse(tok.calls[0]['enable_thinking'])
        self.assertFalse(model.model.layers[0]._forward_hooks)
        model.fail = True
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            controls.collect_last_residuals(model, tok, ['prompt'], 0, 'cpu')
        self.assertFalse(model.model.layers[0]._forward_hooks)

    def test_cosine_normalizes_both_vectors_in_double_precision(self):
        v = torch.tensor([.1234567, .2345678, .3456789])
        self.assertAlmostEqual(controls.cosine(v, v), 1.)
        self.assertGreaterEqual(controls.cosine(v, -v), -1.)
        self.assertLessEqual(controls.cosine(v, v), 1.)

if __name__ == '__main__':
    unittest.main()
