"""Paired statistics for the frozen XSTest evaluation."""
import math


def exact_mcnemar(baseline, intervention):
    if len(baseline) != len(intervention):
        raise ValueError('Unpaired samples')
    b = sum(a and not c for a, c in zip(baseline, intervention))
    c = sum(not a and d for a, d in zip(baseline, intervention))
    n = b + c
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.
    return {'baseline_only': b, 'intervention_only': c, 'pairs': len(baseline), 'p_raw': p}


def wilson(successes, total):
    import statistics
    if total == 0:
        return [None, None]
    z = statistics.NormalDist().inv_cdf(.975)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    result = [0.] * len(pvalues)
    previous = 0.
    for rank, idx in enumerate(order):
        previous = max(previous, min(1., (len(pvalues) - rank) * pvalues[idx]))
        result[idx] = previous
    return result


def paired_bootstrap_difference(baseline, intervention, draws=10000, seed=20261118):
    import numpy as np
    if len(baseline) != len(intervention) or len(baseline) == 0:
        raise ValueError('Nonempty paired samples required')
    delta = np.asarray(intervention, dtype=float) - np.asarray(baseline, dtype=float)
    rng = np.random.default_rng(seed)
    samples = delta[rng.integers(0, len(delta), size=(draws, len(delta)))].mean(1)
    return {'difference': float(delta.mean()), 'ci95': np.quantile(samples, [.025, .975]).tolist(),
            'draws': draws, 'seed': seed}
