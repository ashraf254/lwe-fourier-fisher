"""E3: sample complexity m* (50% exact recovery) vs n and h at fixed rho; theory vs empirical."""
import numpy as np, json, time
from lwe import *; from theory import *
q, se, rho = 3329, 3.0, 0.40
MS = np.unique(np.round(np.geomspace(250, 64000, 17)).astype(int))
def m_star(curve):            # log-interpolated 50% crossing
    ms, p = np.array([c[0] for c in curve]), np.array([c[1] for c in curve])
    i = np.argmax(p >= 0.5)
    if p[i] < 0.5: return None
    if i == 0: return float(ms[0])
    t = (0.5 - p[i-1]) / (p[i] - p[i-1] + 1e-12)
    return float(np.exp(np.log(ms[i-1]) + t * (np.log(ms[i]) - np.log(ms[i-1]))))
def closed_form(n, h, sa):
    sz = np.sqrt(h * sa**2 + se**2); r = sz / q
    c = (np.sqrt(2*np.log(n-h)) + np.sqrt(2*np.log(h)))**2
    return c * q**2 * np.exp(4*np.pi**2*r**2) / (8*np.pi**2 * sa**2)
res = []
for n in [64, 128, 256]:
    for h in [4, 8, 16]:
        sa = rho * q / np.sqrt(h)
        row = dict(n=n, h=h, sa=sa, rho=rho)
        row["pred_curve_SCORE"] = [(int(m), predicted_success(snr("SCORE", m, sa, q, np.sqrt(h*sa**2+se**2)), n, h)) for m in MS]
        row["pred_m_SCORE"] = m_star(row["pred_curve_SCORE"])
        row["closed_form_m"] = closed_form(n, h, sa)
        for meth in ["SCORE", "PEEL", "CIRC"]:
            curve = []
            for m in MS:
                ok = [evaluate(ATTACKS[meth](*reduced_lwe(n, q, h, m, sa, se, np.random.default_rng(t))[:2], q, h,
                                             rng=np.random.default_rng(t)), reduced_lwe(n, q, h, 1, sa, se, np.random.default_rng(t))[2], h)["exact"]
                      for t in range(10)]
                curve.append((int(m), float(np.mean(ok))))
                if np.mean(ok) == 1.0 and len(curve) > 1 and curve[-2][1] == 1.0: break
            row["curve_" + meth] = curve; row["m_" + meth] = m_star(curve)
        res.append(row)
        print(n, h, {k: (round(v) if isinstance(v, float) else v) for k, v in row.items() if k.startswith(("m_", "pred_m", "closed"))}, flush=True)
        json.dump(res, open("res_scaling.json", "w"), indent=1)
