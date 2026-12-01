"""MC5 + MC2: proper Monte-Carlo SNR estimation with bootstrap CIs, and on-support
variance analytic vs measured. Resolves the Table 1 discrepancy as single-draw bias."""
import numpy as np, json
from lwe import *
from theory import snr, moments
q, n, h, se = 3329, 64, 6, 3.0
th = 2 * np.pi / q
R, m = 400, 20000
SA = [200, 400, 500, 600, 800]
def stat(A, b, kind):
    bf = b.astype(float)
    if kind == "LIN": g = bf
    elif kind == "SIN": g = (q / (2 * np.pi)) * np.sin(th * bf)
    else:  # SCORE
        from theory import score_function, estimate_sigma_z
        g = score_function(q, estimate_sigma_z(b, q))(bf)
    return (A.astype(float).T @ g) / len(b)
res = []
for sa in SA:
    sz = np.sqrt(h * sa ** 2 + se ** 2); s = np.zeros(n, dtype=np.int64); s[:h] = 1
    row = dict(sa=sa, rho=sz / q)
    draws = {k: np.zeros((R, n)) for k in ["LIN", "SIN", "SCORE"]}
    for r in range(R):
        A, b, _ = reduced_lwe(n, q, h, m, sa, se, np.random.default_rng(3000 + r), s=s)
        for k in draws: draws[k][r] = stat(A, b, k)
    for k in draws:
        v = draws[k]; mean_S = v[:, s == 1].mean(); std0 = v[:, s == 0].std()
        snr_mc = mean_S / std0
        # bootstrap CI over draws
        bs = []
        for _ in range(500):
            idx = np.random.randint(0, R, R)
            bs.append(v[idx][:, s == 1].mean() / v[idx][:, s == 0].std())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        row[k] = float(snr_mc); row[k + "_lo"] = float(lo); row[k + "_hi"] = float(hi)
        row[k + "_th"] = float(np.sqrt(snr(k if k != "SCORE" else "SCORE", m, sa, q, sz)))
        # on-support vs null noise variance ratio (MC2)
        row[k + "_varratio"] = float(v[:, s == 1].var(0).mean() / v[:, s == 0].var(0).mean())
    res.append(row); print(json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items()}), flush=True)
json.dump(res, open("res_snr.json", "w"), indent=1)
print("DONE")
