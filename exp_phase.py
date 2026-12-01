"""E1+E2: phase diagram over (sigma_a, m) for every attack + theoretical prediction."""
import numpy as np, json, time, sys
from lwe import *
from theory import snr, predicted_success

n, q, h, se = 64, 3329, 6, 3.0
SA = [300, 400, 500, 600, 650, 700, 750, 800, 900]
MS = [1000, 2000, 4000, 8000, 16000]
METHODS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["LIN", "LIN1", "SIN", "SCORE", "CIRC", "SCORE+CIRC"]
TR = int(sys.argv[2]) if len(sys.argv) > 2 else 10
out = sys.argv[3] if len(sys.argv) > 3 else "res_phase.json"
res = []
for sa in SA:
    for m in MS:
        sz = np.sqrt(h * sa ** 2 + se ** 2)
        row = dict(n=n, q=q, h=h, se=se, sa=sa, m=m, rho=sz / q)
        for th in ["LIN", "SIN", "SCORE"]:
            row["pred_" + th] = predicted_success(snr(th, m, sa, q, sz), n, h)
        for meth in METHODS:
            t0 = time.time(); ok = []; rk = []
            for t in range(TR):
                rng = np.random.default_rng(1000 * t + 7)
                A, b, s = reduced_lwe(n, q, h, m, sa, se, rng)
                kw = dict(rng=rng)
                if meth == "MLP": kw = dict(epochs=20, seed=t)
                r = evaluate(ATTACKS[meth](A, b, q, h, **kw), s, h)
                ok.append(r["exact"]); rk.append(r["worst_rank"])
            row[meth] = float(np.mean(ok)); row[meth + "_rank"] = float(np.median(rk))
            row[meth + "_time"] = (time.time() - t0) / TR
        res.append(row)
        print(json.dumps(row), flush=True)
        json.dump(res, open(out, "w"), indent=1)
