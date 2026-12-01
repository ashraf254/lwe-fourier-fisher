"""Revision E1/E2: phase grid with 100 trials, Clopper-Pearson CIs, Brier scores.
Addresses reviewer Major Comment 5 (too few trials) and Comment 4 (calibration)."""
import numpy as np, json, time
from lwe import *
from theory import snr, predicted_success, predicted_success_peel
from stats import clopper_pearson

n, q, h, se = 64, 3329, 6, 3.0
SA = [300, 400, 500, 600, 650, 700, 750, 800, 900]
MS = [1000, 2000, 4000, 8000, 16000]
TR = 100
res = []
t_start = time.time()
for sa in SA:
    for m in MS:
        sz = np.sqrt(h * sa ** 2 + se ** 2)
        row = dict(n=n, q=q, h=h, se=se, sa=sa, m=m, rho=sz / q, trials=TR)
        for th in ["LIN", "SIN", "SCORE"]:
            row["pred_" + th] = predicted_success(snr(th, m, sa, q, sz), n, h)
        row["pred_PEEL"] = predicted_success_peel(m, sa, se, q, n, h)
        for meth in ["LIN1", "SCORE", "PEEL", "SCORE+CIRC"]:
            ok = 0
            for t in range(TR):
                rng = np.random.default_rng(10000 * t + 7)
                A, b, s = reduced_lwe(n, q, h, m, sa, se, rng)
                ok += evaluate(ATTACKS[meth](A, b, q, h, rng=rng), s, h)["exact"]
            lo, hi = clopper_pearson(ok, TR)
            row[meth] = ok / TR; row[meth + "_lo"] = lo; row[meth + "_hi"] = hi
        res.append(row)
        json.dump(res, open("res_phase2.json", "w"), indent=1)
    print(f"sa={sa} done, {time.time()-t_start:.0f}s", flush=True)
print("DONE")
