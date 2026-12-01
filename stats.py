"""Statistical tools for the revision: Clopper-Pearson CIs, Brier score, calibration."""
import numpy as np
from scipy import stats as st


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided CI for a binomial proportion."""
    lo = 0.0 if k == 0 else st.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else st.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def brier(pred, outcomes):
    """Mean squared error between predicted probabilities and 0/1 outcomes."""
    pred = np.asarray(pred, float); outcomes = np.asarray(outcomes, float)
    return float(np.mean((pred - outcomes) ** 2))


def calibration_bins(pred, obs_rate, n_per, nbins=5):
    """Reliability: group predictions into bins, compare mean predicted vs observed."""
    pred = np.asarray(pred); obs = np.asarray(obs_rate)
    edges = np.linspace(0, 1, nbins + 1); out = []
    for b in range(nbins):
        m = (pred >= edges[b]) & (pred < edges[b + 1] + (1e-9 if b == nbins - 1 else 0))
        if m.sum():
            out.append((0.5 * (edges[b] + edges[b + 1]), float(pred[m].mean()),
                        float(obs[m].mean()), int(m.sum())))
    return out
