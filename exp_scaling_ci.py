"""MC9: sample-complexity m* with bootstrap confidence intervals (30 trials/point)."""
import numpy as np, json
from lwe import reduced_lwe, evaluate, ATTACKS
q, se, rho = 3329, 3.0, 0.40
MS = np.unique(np.round(np.geomspace(250, 64000, 15)).astype(int))
TR = 30
def mstar_from(outcomes):  # outcomes: dict m-> list of 0/1; bootstrap the 50% crossing
    ms = sorted(outcomes)
    def crossing(rates):
        p = np.array([rates[m] for m in ms])
        i = np.argmax(p >= 0.5)
        if p[i] < 0.5: return ms[-1]
        if i == 0: return ms[0]
        t = (0.5 - p[i-1]) / (p[i] - p[i-1] + 1e-12)
        return float(np.exp(np.log(ms[i-1]) + t*(np.log(ms[i]) - np.log(ms[i-1]))))
    point = crossing({m: np.mean(outcomes[m]) for m in ms})
    bs = []
    for _ in range(300):
        rates = {m: np.mean(np.random.choice(outcomes[m], len(outcomes[m]))) for m in ms}
        bs.append(crossing(rates))
    return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
res = []
for n in [64, 128, 256]:
    for h in [4, 8, 16]:
        sa = rho * q / np.sqrt(h); row = dict(n=n, h=h, sa=sa, rho=rho)
        for meth in ["SCORE", "PEEL", "SCORE+CIRC"]:
            outc = {}
            for m in MS:
                outc[int(m)] = [evaluate(ATTACKS[meth](*reduced_lwe(n, q, h, int(m), sa, se, np.random.default_rng(t))[:2],
                                q, h, rng=np.random.default_rng(t)),
                                reduced_lwe(n, q, h, 1, sa, se, np.random.default_rng(t))[2], h)["exact"] for t in range(TR)]
                if np.mean(outc[int(m)]) == 1.0 and len([k for k in outc if np.mean(outc[k]) == 1.0]) >= 2: break
            p, lo, hi = mstar_from(outc)
            key = "CIRC" if meth == "SCORE+CIRC" else meth
            row["m_" + key] = round(p); row["m_" + key + "_ci"] = [round(lo), round(hi)]
        res.append(row); print(json.dumps({k: v for k, v in row.items() if not k.endswith("_ci") or True}), flush=True)
        json.dump(res, open("res_scaling_ci.json", "w"), indent=1)
print("DONE")
