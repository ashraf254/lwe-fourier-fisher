"""MC9: BKZ recovery with 50 trials + Clopper-Pearson CIs for the Table 5 rows (m=8000)."""
import numpy as np, json, pickle
from exp_bkz_common import sample
from lwe import evaluate, ATTACKS, sparse_binary_secret
from theory import fourier_profile, predicted_general
from stats import clopper_pearson
q = 3329; TR = 50; m = 8000
rows = [(10, 4), (10, 8), (10, 12), (10, 16), (25, 4), (25, 8), (25, 12), (60, 4), (60, 8)]
res = []
cache = {}
for w, h in rows:
    if w not in cache: cache[w] = pickle.load(open(f"bkz_n80_w{w}.pkl", "rb"))
    d = cache[w]; cnt = {k: 0 for k in ["LIN", "SIN", "SCORE", "PEEL", "SCORE+CIRC"]}
    preds = {"SIN": [], "PEEL": []}
    for t in range(TR):
        rng = np.random.default_rng(300 + t); s = sparse_binary_secret(80, h, rng)
        A, b, E = sample(d, s, rng); A, b = A[:m], b[:m]; S = np.where(s == 1)[0]
        phi, psi, sg = fourier_profile(A, q)
        for meth in cnt: cnt[meth] += evaluate(ATTACKS[meth](A, b, q, h, rng=rng), s, h)["exact"]
        preds["SIN"].append(predicted_general(m, phi, psi, sg, E.std(), q, S))
        preds["PEEL"].append(predicted_general(m, phi, psi, sg, E.std(), q, S, peel=True, trials=200))
    row = dict(w=w, h=h, m=m)
    for meth in cnt:
        lo, hi = clopper_pearson(cnt[meth], TR); row[meth] = cnt[meth] / TR; row[meth + "_ci"] = [round(lo, 2), round(hi, 2)]
    row["pred_SIN"] = float(np.mean(preds["SIN"])); row["pred_PEEL"] = float(np.mean(preds["PEEL"]))
    res.append(row); print(json.dumps({k: v for k, v in row.items() if "_ci" not in k}), flush=True)
    json.dump(res, open("res_bkz_ci.json", "w"), indent=1)
print("DONE")
