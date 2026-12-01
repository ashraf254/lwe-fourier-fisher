"""MC4: nonlinear dependence and direct factorization check on BKZ data + block bootstrap."""
import numpy as np, json, pickle
from exp_bkz_common import sample
from lwe import center, sparse_binary_secret, evaluate, ATTACKS
from theory import fourier_profile
q = 3329; th = 2 * np.pi / q


def dcov(x, y):
    """Distance covariance (nonlinear dependence); 0 iff independent."""
    x = x.reshape(-1, 1).astype(float); y = y.reshape(-1, 1).astype(float)
    a = np.abs(x - x.T); b = np.abs(y - y.T)
    A = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    B = b - b.mean(0) - b.mean(1)[:, None] + b.mean()
    return np.sqrt(max((A * B).mean(), 0))


def dcor(x, y):
    dxy = dcov(x, y); dxx = dcov(x, x); dyy = dcov(y, y)
    return dxy / np.sqrt(dxx * dyy + 1e-12)


res = {}
for w in [10, 25, 60]:
    d = pickle.load(open(f"bkz_n80_w{w}.pkl", "rb"))
    rng = np.random.default_rng(0); s = sparse_binary_secret(80, 6, rng)
    A, b, E = sample(d, s, rng)
    sub = A[:400]  # distance correlation is O(N^2); subsample rows
    # nonlinear dependence on a random set of column pairs
    pairs = rng.choice(80, (40, 2)); dcs = [dcor(sub[:, i], sub[:, j]) for i, j in pairs if i != j]
    lin = [abs(np.corrcoef(A[:, i], A[:, j])[0, 1]) for i, j in pairs if i != j]
    # direct factorization check: E[a_i sin(theta b)] empirical vs psi_i * prod_{j in S\i} phi_j * phi_e
    phi, psi, sig = fourier_profile(A, q)
    S = np.where(s == 1)[0]; phi_e = np.exp(-2 * np.pi ** 2 * E.std() ** 2 / q ** 2)
    rel = []
    for i in S:
        lhs = np.mean(A[:, i] * np.sin(th * b))
        rhs = psi[i] * np.prod([phi[j] for j in S if j != i]) * phi_e
        if abs(rhs) > 1e-6 * psi[i]: rel.append(abs(lhs - rhs) / (abs(rhs) + 1e-9))
    res[f"w{w}"] = dict(dcor_mean=float(np.mean(dcs)), dcor_max=float(np.max(dcs)),
                        lincorr_mean=float(np.mean(lin)),
                        factorization_rel_err_median=float(np.median(rel)) if rel else None,
                        n_support_nonzero_rhs=len(rel))
    print(w, res[f"w{w}"], flush=True)

# block bootstrap vs iid bootstrap: effective sample size for a recovery rate
d = pickle.load(open("bkz_n80_w25.pkl", "rb"))
rates_iid = []; rates_block = []
for t in range(30):
    rng = np.random.default_rng(200 + t); s = sparse_binary_secret(80, 8, rng)
    A, b, E = sample(d, s, rng)
    # iid bootstrap over rows vs block bootstrap over 80-row blocks
    nb = len(A) // 80
    # single recovery outcome is deterministic given data; instead measure variance of the
    # SCORE statistic's lead margin under the two resamplings (proxy for effective n)
    base = (A[:4000].astype(float).T @ np.sin(th * b[:4000])) / 4000
    def margin(idx):
        Ai, bi = A[idx], b[idx]
        v = (Ai.astype(float).T @ np.sin(th * bi)) / len(idx)
        return np.sort(v)[-1] - np.sort(v)[-9]
    m_iid = [margin(rng.integers(0, 4000, 4000)) for _ in range(40)]
    blk = [np.concatenate([np.arange(k * 80, k * 80 + 80) for k in rng.integers(0, nb, 50)]) for _ in range(40)]
    m_blk = [margin(bk[:4000]) for bk in blk]
    rates_iid.append(np.std(m_iid)); rates_block.append(np.std(m_blk))
ess_ratio = float(np.mean(rates_iid) / np.mean(rates_block)) ** 2
res["block_bootstrap"] = dict(iid_margin_std=float(np.mean(rates_iid)),
                              block_margin_std=float(np.mean(rates_block)),
                              effective_sample_fraction=ess_ratio)
print("block bootstrap", res["block_bootstrap"], flush=True)
json.dump(res, open("res_depend.json", "w"), indent=1)
print("DONE")
