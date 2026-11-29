"""Tests for shuffled_label_null.py."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from shuffled_label_null import run_contrast_permutation_null


class TestShuffledLabelNull(unittest.TestCase):
    def test_separates_true_signal_from_shuffled_null(self) -> None:
        rng = torch.Generator().manual_seed(42)
        n_h, n_b, n_layers, n_units = 20, 20, 4, 64
        harmful_last = torch.randn(n_h, n_layers, n_units, generator=rng)
        harmless_last = torch.randn(n_b, n_layers, n_units, generator=rng)
        harmful_mean = torch.randn(n_h, n_layers, n_units, generator=rng)
        harmless_mean = torch.randn(n_b, n_layers, n_units, generator=rng)

        # Inject strong signal into last_token at layer 2 correlated with attribution
        signal = torch.linspace(0.0, 4.0, n_units)
        harmful_last[:, 2, :] += signal
        attr_scores = signal.numpy()

        res = run_contrast_permutation_null(
            harmful_last,
            harmless_last,
            harmful_mean,
            harmless_mean,
            attr_scores,
            peak_attr_layer=2,
            n_perms=19,
            seed=7,
        )
        self.assertGreater(res["peak_last_token_abs_d"]["observed"], res["peak_last_token_abs_d"]["null_max"])
        self.assertAlmostEqual(res["peak_last_token_abs_d"]["p_empirical"], 1.0 / 20.0)
        self.assertGreater(res["delta_rho_last_minus_mean"]["observed"], 0.5)
        self.assertLess(abs(res["delta_rho_last_minus_mean"]["null_mean"]), 0.15)


if __name__ == "__main__":
    unittest.main()
