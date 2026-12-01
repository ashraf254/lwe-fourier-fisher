"""
Core library: LWE sample generation (raw and reduced) and secret-recovery attacks.

Notation
  n      : dimension
  q      : modulus
  h      : Hamming weight of the sparse binary secret s in {0,1}^n
  m      : number of samples
  sigma_a: std of the (centered) entries of the reduced vectors a
  sigma_e: std of the (possibly amplified) error
  rho    : sqrt(h*sigma_a^2 + sigma_e^2) / q   (effective wrap parameter)
"""
import numpy as np

# ---------------------------------------------------------------- utilities
def center(x, q):
    """Map integers mod q to the centered interval (-q/2, q/2]."""
    x = np.mod(x, q)
    return np.where(x > q // 2, x - q, x)


def sparse_binary_secret(n, h, rng):
    s = np.zeros(n, dtype=np.int64)
    s[rng.choice(n, h, replace=False)] = 1
    return s


def rho_of(h, sigma_a, sigma_e, q):
    return np.sqrt(h * sigma_a ** 2 + sigma_e ** 2) / q


# ---------------------------------------------------------------- data
def reduced_lwe(n, q, h, m, sigma_a, sigma_e, rng, s=None):
    """Synthetic model of preprocessed (lattice-reduced) LWE samples:
    entries of a are centered discrete Gaussians of std sigma_a (taken mod q),
    error is a discrete Gaussian of std sigma_e. sigma_a >= q/sqrt(12) ~ uniform."""
    if s is None:
        s = sparse_binary_secret(n, h, rng)
    if sigma_a is None or sigma_a >= q:          # uniform (unreduced) LWE
        A = rng.integers(0, q, size=(m, n))
    else:
        A = np.rint(rng.normal(0, sigma_a, size=(m, n))).astype(np.int64)
    e = np.rint(rng.normal(0, sigma_e, size=m)).astype(np.int64)
    b = np.mod(A @ s + e, q)
    return center(A, q), center(b, q), s


# ---------------------------------------------------------------- scoring
def topk_guess(scores, h):
    g = np.zeros(len(scores), dtype=np.int64)
    g[np.argsort(-scores)[:h]] = 1
    return g


def verify(A, b, guess, q, sigma_e, tol=4.0):
    """Classical check: residual b - A.guess must look like the small error."""
    r = center(b - A @ guess, q)
    return np.std(r) < tol * max(sigma_e, 1.0) * 1.5


def evaluate(scores, s, h):
    """exact: top-h scores = support. rank: worst rank of a true 1-bit (h-1 is perfect)."""
    order = np.argsort(-scores)
    pos = np.empty_like(order); pos[order] = np.arange(len(order))
    worst = pos[s == 1].max()
    return dict(exact=bool(worst == h - 1), worst_rank=int(worst))


# ---------------------------------------------------------------- attacks
def attack_lin(A, b, q, h, **kw):
    """Least squares on centered values (ignores modular wrap-around)."""
    x, *_ = np.linalg.lstsq(A.astype(float), b.astype(float), rcond=None)
    return x


def attack_circ(A, b, q, h, steps=400, lr=0.05, restarts=1, init="lin",
                rng=None, anneal=True, **kw):
    """Proposed: circular (angular) regression.
    Maximise  L(x) = mean_j cos(2*pi*(b_j - <a_j, x>)/q)  over x in [0,1]^n.
    This is the von-Mises maximum-likelihood objective for LWE; it is exactly
    insensitive to modular wrap-around. Optimised with Adam (numpy), with
    an optional temperature schedule that smooths the landscape early on."""
    rng = rng or np.random.default_rng(0)
    m, n = A.shape
    Af = A.astype(float); bf = b.astype(float)
    best, best_val = None, -np.inf
    for r in range(restarts):
        if init == "lin" and r == 0:
            x = np.clip(attack_lin(A, b, q, h), 0, 1)
        elif init == "score" and r == 0:
            x0 = attack_score(A, b, q, h)
            x = np.clip(x0 / np.sort(x0)[-h:].mean(), 0, 1)
        else:
            x = rng.uniform(0, 1, n) * (h / n) * 2
        mom = np.zeros(n); vel = np.zeros(n)
        for t in range(1, steps + 1):
            # annealing: scale angles by k<=1 early (wider basin), k->1 at the end
            k = min(1.0, 0.25 + t / (0.6 * steps)) if anneal else 1.0
            theta = 2 * np.pi * k * (bf - Af @ x) / q
            # gradient of mean cos(theta) wrt x:  mean sin(theta) * 2pi k/q * a
            g = (np.sin(theta) @ Af) * (2 * np.pi * k / q) / m
            # ascend
            mom = 0.9 * mom + 0.1 * g
            vel = 0.999 * vel + 0.001 * g * g
            mh = mom / (1 - 0.9 ** t); vh = vel / (1 - 0.999 ** t)
            x = np.clip(x + lr * mh / (np.sqrt(vh) + 1e-12), -0.5, 1.5)
        val = np.mean(np.cos(2 * np.pi * (bf - Af @ x) / q))
        if val > best_val:
            best, best_val = x.copy(), val
    return best


def attack_mlp(A, b, q, h, hidden=256, epochs=40, lr=1e-3, batch=256,
               seed=0, arch="mlp", **kw):
    """SALSA-style neural attack: train f(a) -> b (angular output),
    then recover s with the distinguisher  f(a + c e_i) - f(a)."""
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    m, n = A.shape
    X = torch.tensor(A / (q / 2), dtype=torch.float32)
    ang = 2 * np.pi * b / q
    Y = torch.tensor(np.stack([np.cos(ang), np.sin(ang)], 1), dtype=torch.float32)

    if arch == "mlp":
        net = nn.Sequential(nn.Linear(n, hidden), nn.GELU(),
                            nn.Linear(hidden, hidden), nn.GELU(),
                            nn.Linear(hidden, 2))
        fwd = net
    else:  # tiny transformer: one token per coordinate (value embedding + position)
        d = 64
        class TinyT(nn.Module):
            def __init__(s_):
                super().__init__()
                s_.val = nn.Linear(1, d); s_.pos = nn.Parameter(torch.randn(n, d) * .02)
                layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0,
                                                   batch_first=True, norm_first=True)
                s_.enc = nn.TransformerEncoder(layer, 2)
                s_.out = nn.Linear(d, 2)
            def forward(s_, x):
                z = s_.val(x.unsqueeze(-1)) + s_.pos
                return s_.out(s_.enc(z).mean(1))
        net = TinyT(); fwd = net
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        perm = torch.randperm(m)
        for i in range(0, m, batch):
            idx = perm[i:i + batch]
            out = fwd(X[idx])
            out = out / (out.norm(dim=1, keepdim=True) + 1e-6)
            loss = ((out - Y[idx]) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    # distinguisher
    net.eval()
    with torch.no_grad():
        P = X[: min(m, 2000)]
        base = fwd(P); base_ang = torch.atan2(base[:, 1], base[:, 0])
        c = max(1.0, A.std()) / (q / 2)            # shift by ~one std of a
        cq = c * q / 2
        scores = np.zeros(n)
        for i in range(n):
            Pi = P.clone(); Pi[:, i] += c
            o = fwd(Pi); a_ = torch.atan2(o[:, 1], o[:, 0])
            d_ = torch.remainder(a_ - base_ang + np.pi, 2 * np.pi) - np.pi
            # expected angle shift if s_i = 1 is 2*pi*cq/q
            scores[i] = float(torch.cos(d_ - 2 * np.pi * cq / q).mean()
                              - torch.cos(d_).mean())
    return scores


def _one_step(A, g_vals):
    """Per-column standardised correlation: t_i = sum_j a_ji g(b_j) / (m sigma_i).
    For iid columns this is the plain one-step estimator up to a constant;
    with heterogeneous columns (BKZ cool/cruel structure) it equalises noise."""
    Af = A.astype(float)
    return (Af.T @ g_vals) / len(g_vals) / (Af.std(0) + 1e-9)


def attack_sin(A, b, q, h, **kw):
    """One-step circular correlation (first-order version of CIRC)."""
    return _one_step(A, (q / (2 * np.pi)) * np.sin(2 * np.pi * b / q))


def attack_score(A, b, q, h, **kw):
    """One-step estimator with the Fisher-optimal wrapped-normal score g*.
    sigma_z is estimated from the data (no knowledge of h or sigma_e needed)."""
    from theory import score_function, estimate_sigma_z
    sz = estimate_sigma_z(b, q)
    return _one_step(A, score_function(q, sz)(b.astype(float)))


def attack_lin1(A, b, q, h, **kw):
    """One-step version of LIN (plain correlation, no decorrelation)."""
    return _one_step(A, b.astype(float))


ATTACKS = {"LIN1": attack_lin1, "SIN": attack_sin, "SCORE": attack_score,
           "SCORE+CIRC": lambda A, b, q, h, **k: attack_circ(A, b, q, h, init="score", **k),
"LIN": attack_lin, "CIRC": attack_circ, "MLP": attack_mlp,
           "TRF": lambda *a, **k: attack_mlp(*a, arch="trf", **k)}


def attack_peel(A, b, q, h, **kw):
    """Proposed: score-based peeling (successive cancellation).
    Repeat h times: one-step Fisher-score estimate on the residual b - A.s_found,
    accept the single most confident new coordinate, subtract it, re-estimate sigma_z.
    Each accepted bit lowers the effective rho for the remaining ones.
    Returns scores whose top-h set is the recovered support."""
    from theory import score_function, estimate_sigma_z
    n = A.shape[1]; Af = A.astype(float)
    found = np.zeros(n, dtype=np.int64); scores = np.zeros(n)
    for k in range(h):
        r = center(b - A @ found, q).astype(float)
        sz = estimate_sigma_z(r, q)
        x = (Af.T @ score_function(q, sz)(r)) / len(r) / (Af.std(0) + 1e-9)
        x[found == 1] = -np.inf
        i = int(np.argmax(x)); found[i] = 1; scores[i] = h - k + 1e6
    rest = np.where(found == 0)[0]
    scores[rest] = x[rest] if np.isfinite(x[rest]).all() else 0
    return scores


ATTACKS["PEEL"] = attack_peel
