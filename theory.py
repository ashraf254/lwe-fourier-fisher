"""
Theory: one-step (correlation) estimators for sparse-binary LWE with reduced samples.

For any q-periodic score function g, the one-step estimator
    x_i = (1/(m sigma_a^2)) * sum_j a_ji g(b_j)
satisfies (Stein's lemma, Gaussian a):
    E[x_i] = s_i * E[g'(z)],   Var[x_i] ~= E[g(z)^2] / (m sigma_a^2),
where z = <a,s> + e  ~ N(0, sigma_z^2) observed mod q (wrapped normal).
SNR_g = m sigma_a^2 E[g']^2 / E[g^2].
By Cauchy-Schwarz the optimum is the wrapped-normal score g* = -p_w'/p_w,
giving SNR* = m sigma_a^2 J(rho), with J the Fisher information of the
wrapped normal location family.
"""
import numpy as np
from scipy.stats import norm


def wrapped_density(q, sigma_z, K=6, grid=None):
    """Wrapped normal density and derivative on a grid over (-q/2, q/2]."""
    if grid is None:
        grid = np.linspace(-q / 2, q / 2, 4001)
    p = np.zeros_like(grid); dp = np.zeros_like(grid)
    for k in range(-K, K + 1):
        u = grid + k * q
        pk = norm.pdf(u, scale=sigma_z)
        p += pk; dp += -u / sigma_z ** 2 * pk
    return grid, p, dp


def moments(q, sigma_z):
    """Return E[g'], E[g^2] for g in {LIN (sawtooth), SIN, SCORE}."""
    x, p, dp = wrapped_density(q, sigma_z)
    w = p / np.trapezoid(p, x)
    rho = sigma_z / q
    out = {}
    # LIN: sawtooth f(z)=centered z. E[f'] = 2 sum_k (-1)^{k+1} exp(-2 pi^2 k^2 rho^2)
    k = np.arange(1, 200)
    a_lin = 2 * np.sum((-1.0) ** (k + 1) * np.exp(-2 * np.pi ** 2 * k ** 2 * rho ** 2))
    out["LIN"] = (a_lin, np.trapezoid(w * x ** 2, x))
    # SIN: g = (q/2pi) sin(2 pi z / q)
    a_sin = np.exp(-2 * np.pi ** 2 * rho ** 2)
    out["SIN"] = (a_sin, (q / (2 * np.pi)) ** 2 * 0.5 * (1 - np.exp(-8 * np.pi ** 2 * rho ** 2)))
    # SCORE: J = E[(p'/p)^2]
    J = np.trapezoid(dp ** 2 / np.maximum(p, 1e-300), x) / np.trapezoid(p, x)
    out["SCORE"] = (J, J)          # g*=-p'/p : E[g*'] = J, E[g*^2] = J
    return out


def snr(method, m, sigma_a, q, sigma_z):
    a, v = moments(q, sigma_z)[method]
    return m * sigma_a ** 2 * a ** 2 / v


def predicted_success(snr_val, n, h, trials=4000, rng=None):
    """Parameter-free prediction: P(min of h N(sqrt(SNR),1) > max of n-h N(0,1))."""
    rng = rng or np.random.default_rng(123)
    ones = rng.normal(np.sqrt(max(snr_val, 0)), 1, size=(trials, h)).min(1)
    zeros = rng.normal(0, 1, size=(trials, n - h)).max(1)
    return float(np.mean(ones > zeros))


def score_function(q, sigma_z):
    """Return a callable g*(b) for centered integer b (vectorised)."""
    x, p, dp = wrapped_density(q, sigma_z)
    g = -dp / np.maximum(p, 1e-300)
    return lambda b: np.interp(b, x, g)


def estimate_sigma_z(b, q):
    """Estimate sigma_z from the circular mean resultant: E cos(2 pi b/q) = exp(-2 pi^2 rho^2)."""
    R = np.abs(np.mean(np.exp(2j * np.pi * b / q)))
    R = np.clip(R, 1e-6, 1 - 1e-9)
    return q * np.sqrt(-np.log(R) / (2 * np.pi ** 2))


def predicted_success_peel(m, sigma_a, sigma_e, q, n, h, trials=4000, rng=None):
    """Greedy peeling prediction: at step k (k correct bits removed) the remaining
    h-k support statistics ~ N(sqrt(SNR_k),1), zeros ~ N(0,1); step succeeds if the
    best remaining support stat beats the best zero. Steps treated as independent."""
    rng = rng or np.random.default_rng(321)
    p = np.ones(trials, dtype=bool)
    for k in range(h):
        sz = np.sqrt((h - k) * sigma_a ** 2 + sigma_e ** 2)
        mu = np.sqrt(max(snr("SCORE", m, sigma_a, q, sz), 0))
        ones = rng.normal(mu, 1, size=(trials, h - k)).max(1)
        zeros = rng.normal(0, 1, size=(trials, n - h)).max(1)
        p &= ones > zeros
    return float(p.mean())


# ------------------------------------------------ heterogeneous column variances
def _score_moment(q, sigma_z):
    return moments(q, sigma_z)["SCORE"][0]


def predicted_success_het(m, sig, sigma_e, q, support, method="SCORE", trials=4000, rng=None):
    """One-step prediction with per-column std sig[i] (e.g. BKZ cool/cruel profile).
    SNR_i = m sig_i^2 E[g']^2/E[g^2],  sigma_z^2 = sum_{i in S} sig_i^2 + sigma_e^2."""
    rng = rng or np.random.default_rng(7)
    S = np.asarray(support); n = len(sig)
    sz = np.sqrt(np.sum(sig[S] ** 2) + sigma_e ** 2)
    a, v = moments(q, sz)[method]
    mu = np.sqrt(m * sig[S] ** 2 * a ** 2 / v)
    ones = (rng.normal(size=(trials, len(S))) + mu).min(1)
    zeros = rng.normal(size=(trials, n - len(S))).max(1)
    return float(np.mean(ones > zeros))


def predicted_success_peel_het(m, sig, sigma_e, q, support, trials=4000, rng=None):
    """Greedy peeling with heterogeneous columns: at each step the remaining support
    coordinate with the largest statistic must beat every zero; remove it and recurse."""
    rng = rng or np.random.default_rng(8)
    n = len(sig); S = list(support); nz = n - len(S); ok = 0
    for t in range(trials):
        rem = list(S); good = True
        while rem:
            sz = np.sqrt(np.sum(sig[rem] ** 2) + sigma_e ** 2)
            J = moments(q, sz)["SCORE"][0] if False else None
            a, v = _cached(q, sz)
            stats = rng.normal(size=len(rem)) + np.sqrt(m * sig[rem] ** 2 * a ** 2 / v)
            if stats.max() <= rng.normal(size=nz).max(): good = False; break
            rem.pop(int(np.argmax(stats)))
        ok += good
    return ok / trials


_cache = {}
def _cached(q, sz):
    key = (q, round(float(sz), 0))
    if key not in _cache: _cache[key] = moments(q, key[1])["SCORE"]
    return _cache[key]


# ------------------------------------------------ general Fourier theory (any column law)
def fourier_profile(A, q):
    """Per-column statistics that fully determine one-step circular correlation:
    phi_i = E cos(theta a_i)          (Fourier coefficient / characteristic fn at theta=2pi/q)
    psi_i = E a_i sin(theta a_i)      ('self' signal; = sigma^2 theta phi for Gaussian)
    sig_i = std(a_i)."""
    th = 2 * np.pi / q; Af = A.astype(float)
    return (np.mean(np.cos(th * Af), 0), np.mean(Af * np.sin(th * Af), 0), Af.std(0))


def _fourier_snr(m, phi, psi, sig, rem, phi_e):
    """Standardised one-step SIN statistic for each remaining support coordinate:
    mu_i = psi_i prod_{j in rem, j!=i} phi_j phi_e ;  noise std = sig_i sqrt(E sin^2)/sqrt(m)."""
    rem = np.asarray(rem)
    P = np.prod(phi[rem]) * phi_e
    with np.errstate(divide="ignore", invalid="ignore"):
        others = np.where(np.abs(phi[rem]) > 1e-12, P / phi[rem],
                          np.array([np.prod(np.delete(phi[rem], k)) * phi_e for k in range(len(rem))]))
    mu = psi[rem] * others
    var_sin = 0.5                                   # E sin^2(theta b) ~ 1/2 once b is spread
    return mu / (sig[rem] * np.sqrt(var_sin / m))


def predicted_general(m, phi, psi, sig, sigma_e, q, support, peel=False, trials=1000, rng=None):
    """Parameter-free prediction from the empirical Fourier profile.
    peel=False: one-step exact recovery; peel=True: greedy successive cancellation."""
    rng = rng or np.random.default_rng(11)
    n = len(phi); S = list(support); nz = n - len(S)
    phi_e = np.exp(-2 * np.pi ** 2 * sigma_e ** 2 / q ** 2)
    if not peel:
        z = _fourier_snr(m, phi, psi, sig, S, phi_e)
        ones = (rng.normal(size=(trials, len(S))) + z).min(1)
        return float(np.mean(ones > rng.normal(size=(trials, nz)).max(1)))
    ok = 0
    for t in range(trials):
        rem = list(S); good = True
        while rem:
            stats = rng.normal(size=len(rem)) + _fourier_snr(m, phi, psi, sig, rem, phi_e)
            if stats.max() <= rng.normal(size=nz).max(): good = False; break
            rem.pop(int(np.argmax(stats)))
        ok += good
    return ok / trials
