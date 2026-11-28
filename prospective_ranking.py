"""Prospective fixed-layer contrast-stratified panel and conditional rank analysis."""
import math
import random
import numpy as np


def select_panel(contrast, excluded, per_stratum=8, seed=20261203):
    contrast = np.asarray(contrast, dtype=float)
    if any(not isinstance(i, int) or i < 0 or i >= len(contrast) for i in excluded):
        raise ValueError('Excluded neuron identifiers must be literal valid integer indices')
    eligible = [i for i, d in enumerate(contrast) if i not in excluded and np.isfinite(d) and abs(d) > 1e-6]
    ordered = sorted(eligible, key=lambda i: (-abs(contrast[i]), i))
    n = len(ordered)
    tail = math.ceil(.05 * n)
    pools = {'high': ordered[:tail], 'middle': ordered[math.floor(.45*n):math.ceil(.55*n)], 'low': ordered[-tail:]}
    rng = random.Random(seed)
    selected, used = [], set()
    for name in ['high', 'middle', 'low', 'random']:
        pool = ordered if name == 'random' else pools[name]
        candidates = [i for i in pool if i not in used]
        if len(candidates) < per_stratum:
            raise ValueError('Insufficient eligible columns in a declared stratum')
        for neuron in rng.sample(candidates, per_stratum):
            used.add(neuron)
            selected.append({'neuron': neuron, 'stratum': name, 'legacy_contrast': float(contrast[neuron]),
                             'predicted_dose_sign': -1 if contrast[neuron] > 0 else 1})
    return selected


def rank_association(contrast, reductions, strata, draws=10000, seed=20261205):
    from scipy.stats import spearmanr
    x = np.asarray(contrast, dtype=float)
    delta = np.asarray(reductions, dtype=float)
    strata = np.asarray(strata)
    if delta.ndim != 2 or len(x) != delta.shape[0] or len(strata) != len(x) or delta.shape[1] == 0:
        raise ValueError('Neuron-by-prompt paired reductions and aligned strata required')
    count = np.isfinite(delta).sum(1)
    means = np.divide(np.nansum(delta, axis=1), count, out=np.full(len(x), np.nan), where=count > 0)
    valid = np.isfinite(x) & np.isfinite(means)
    rho = float(spearmanr(x[valid], means[valid]).statistic) if valid.sum() >= 3 and np.ptp(x[valid]) > 0 and np.ptp(means[valid]) > 0 else None
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == group) for group in sorted(set(strata.tolist()))]
    values = []
    for _ in range(draws):
        neurons = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        prompts = rng.integers(0, delta.shape[1], size=delta.shape[1])
        sampled = delta[neurons][:, prompts]
        counts = np.isfinite(sampled).sum(1)
        y = np.divide(np.nansum(sampled, axis=1), counts, out=np.full(len(neurons), np.nan), where=counts > 0)
        a = x[neurons]
        mask = np.isfinite(a) & np.isfinite(y)
        if mask.sum() >= 3 and np.ptp(a[mask]) > 0 and np.ptp(y[mask]) > 0:
            values.append(float(spearmanr(a[mask], y[mask]).statistic))
    return {'rho': rho, 'ci95': np.quantile(values, [.025, .975]).tolist() if values else [None, None],
            'valid_resamples': len(values), 'requested_resamples': draws, 'seed': seed,
            'neurons': len(x), 'prompts': delta.shape[1],
            'scope': 'Conditional two-way bootstrap: within-stratum neurons and shared paired prompts; not population-wide or causal inference'}


def choose_validation_sign(positive, negative, fallback_sign):
    p, m = np.asarray(positive, dtype=float), np.asarray(negative, dtype=float)
    if p.ndim != 1 or p.shape != m.shape or fallback_sign not in [-1, 1]:
        raise ValueError('Aligned validation outcomes and a declared tie sign required')
    mask = np.isfinite(p) & np.isfinite(m)
    n = int(mask.sum())
    difference = float(p[mask].mean() - m[mask].mean()) if n else 0.
    sign = 1 if difference < 0 else -1 if difference > 0 else fallback_sign
    return {'sign': sign, 'n_paired_validation': n, 'positive_minus_negative_refusal': difference if n else None,
            'tie_rule_applied': difference == 0, 'tie_rule': 'predeclared contrast-derived sign; no test outcomes used'}
