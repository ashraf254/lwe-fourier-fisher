"""Extended attacks and ablations for the second revision.
- STEP-LIN: successive cancellation with a LINEAR (least-squares) score -> stepwise-
  regression baseline (MC10) and the no-Fisher ablation of PEEL (MC13).
- PEEL variants for ablation: no re-estimation of sigma_z, random order baseline.
- CIRC variants: random init, no annealing, short budget.
- Ternary-secret data and recovery (MC11)."""
import numpy as np
from lwe import center, reduced_lwe
from theory import score_function, estimate_sigma_z


# ---------------- PEEL ablations ----------------
def peel_variant(A, b, q, h, score="fisher", reest=True, **kw):
    """Successive cancellation. score in {fisher, linear, sin}. reest: re-estimate sigma_z."""
    n = A.shape[1]; Af = A.astype(float)
    found = np.zeros(n, dtype=np.int64); scores = np.zeros(n)
    sz0 = estimate_sigma_z(b, q)
    for k in range(h):
        r = center(b - A @ found, q).astype(float)
        sz = estimate_sigma_z(r, q) if reest else sz0
        if score == "fisher":
            g = score_function(q, sz)(r)
        elif score == "sin":
            g = (q / (2 * np.pi)) * np.sin(2 * np.pi * r / q)
        else:  # linear least-squares residual correlation
            g = r
        x = (Af.T @ g) / len(r) / (Af.std(0) + 1e-9)
        x[found == 1] = -np.inf
        i = int(np.argmax(x)); found[i] = 1; scores[i] = h - k + 1e6
    return scores


def attack_steplin(A, b, q, h, **kw):
    return peel_variant(A, b, q, h, score="linear", **kw)


def attack_peel_noreest(A, b, q, h, **kw):
    return peel_variant(A, b, q, h, score="fisher", reest=False, **kw)


# ---------------- CIRC ablations ----------------
def circ_variant(A, b, q, h, init="score", anneal=True, steps=400, rng=None, **kw):
    from lwe import attack_circ
    return attack_circ(A, b, q, h, init=init, anneal=anneal, steps=steps, rng=rng)


# ---------------- Ternary secrets (MC11) ----------------
def sparse_ternary_secret(n, h, rng):
    s = np.zeros(n, dtype=np.int64)
    idx = rng.choice(n, h, replace=False)
    s[idx] = rng.choice([-1, 1], h)
    return s


def reduced_lwe_ternary(n, q, h, m, sigma_a, sigma_e, rng, s=None):
    if s is None:
        s = sparse_ternary_secret(n, h, rng)
    A = np.rint(rng.normal(0, sigma_a, size=(m, n))).astype(np.int64)
    e = np.rint(rng.normal(0, sigma_e, size=m)).astype(np.int64)
    b = np.mod(A @ s + e, q)
    return center(A, q), center(b, q), s


def evaluate_ternary(scores_signed, s, h):
    """scores_signed: signed estimate x_i (sign = secret sign). Support = top-h |x|;
    recovery requires correct support AND correct signs on it."""
    order = np.argsort(-np.abs(scores_signed))
    sup = order[:h]
    pred = np.zeros(len(s), dtype=np.int64)
    pred[sup] = np.sign(scores_signed[sup]).astype(np.int64)
    return dict(exact=bool(np.array_equal(pred, s)),
                support_ok=bool(set(sup.tolist()) == set(np.where(s != 0)[0].tolist())))


def attack_score_ternary(A, b, q, h, **kw):
    """One-step Fisher score; for ternary the estimator is signed (sign recovers +/-1)."""
    sz = estimate_sigma_z(b, q)
    g = score_function(q, sz)(b.astype(float))
    return (A.astype(float).T @ g) / len(b) / (A.std(0) + 1e-9)


def attack_peel_ternary(A, b, q, h, **kw):
    """Signed successive cancellation for ternary secrets."""
    n = A.shape[1]; Af = A.astype(float); found = np.zeros(n); scores = np.zeros(n)
    for k in range(h):
        r = center(b - A @ found.astype(np.int64), q).astype(float)
        sz = estimate_sigma_z(r, q)
        x = (Af.T @ score_function(q, sz)(r)) / len(r) / (Af.std(0) + 1e-9)
        x[found != 0] = 0.0
        i = int(np.argmax(np.abs(x))); found[i] = np.sign(x[i]); scores[i] = (h - k + 1e6) * np.sign(x[i])
    return scores if np.any(scores) else x
