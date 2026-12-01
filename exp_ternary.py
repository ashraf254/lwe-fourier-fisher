"""MC11: sparse ternary secrets. Two-sided Fourier identity holds (symmetric law).
Recovery requires correct support AND signs. 50 trials, Clopper-Pearson CIs."""
import numpy as np, json
from attacks_ext import reduced_lwe_ternary, evaluate_ternary, attack_score_ternary, attack_peel_ternary, circ_variant
from lwe import center
from theory import snr, predicted_success
from stats import clopper_pearson
q, n, se, TR = 3329, 64, 3.0, 50
def circ_ternary(A, b, h, g):
    # relax to [-1.5,1.5]; sign of coordinate gives ternary sign
    from lwe import attack_circ
    x = attack_circ(A, b, q, h, init="score", rng=g)
    return x - 0.5  # shift so that 0/1 binary relax maps roughly to signed; use raw score sign via peel instead
res = []
for sa in [300, 450, 550, 650]:
    for h in [4, 6, 8]:
        sz = np.sqrt(h * sa ** 2 + se ** 2)
        row = dict(sa=sa, h=h, rho=float(sz / q))
        for name, fn, needs_rng in [("SCORE-t", attack_score_ternary, False),
                                     ("PEEL-t", attack_peel_ternary, False)]:
            ok = 0; sup = 0
            for t in range(TR):
                g = np.random.default_rng(100 + t)
                A, b, s = reduced_lwe_ternary(n, q, h, 8000, sa, se, g)
                r = evaluate_ternary(fn(A, b, q, h), s, h); ok += r["exact"]; sup += r["support_ok"]
            lo, hi = clopper_pearson(ok, TR)
            row[name] = ok / TR; row[name + "_sup"] = sup / TR; row[name + "_ci"] = [round(lo, 3), round(hi, 3)]
        # theory prediction (support identifiability uses same SNR; sign adds negligible cost at these SNR)
        row["pred_support"] = predicted_success(snr("SCORE", 8000, sa, q, sz), n, h)
        res.append(row); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
json.dump(res, open("res_ternary.json", "w"), indent=1)
print("DONE")
