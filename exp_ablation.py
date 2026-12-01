"""MC13: ablations for PEEL and CIRC, 50 trials with Clopper-Pearson CIs."""
import numpy as np, json
from lwe import reduced_lwe, evaluate, ATTACKS, attack_circ
from attacks_ext import attack_steplin, attack_peel_noreest, circ_variant
from stats import clopper_pearson
q, n, h, se, TR = 3329, 64, 6, 3.0, 50
SA = [600, 650, 700, 750]; m = 8000
peel_methods = {
    "SCORE (no cancellation)": lambda A, b: ATTACKS["SCORE"](A, b, q, h),
    "STEP-LIN (cancel, linear score)": lambda A, b: attack_steplin(A, b, q, h),
    "PEEL-noReest (cancel, Fisher, no re-est)": lambda A, b: attack_peel_noreest(A, b, q, h),
    "PEEL (full)": lambda A, b: ATTACKS["PEEL"](A, b, q, h),
}
circ_methods = {
    "CIRC rand-init, no-anneal, 100 steps": lambda A, b, g: circ_variant(A, b, q, h, init="rand", anneal=False, steps=100, rng=g),
    "CIRC rand-init, anneal, 400 steps": lambda A, b, g: circ_variant(A, b, q, h, init="rand", anneal=True, steps=400, rng=g),
    "CIRC score-init, no-anneal, 400 steps": lambda A, b, g: circ_variant(A, b, q, h, init="score", anneal=False, steps=400, rng=g),
    "CIRC (full: score-init, anneal, 400)": lambda A, b, g: circ_variant(A, b, q, h, init="score", anneal=True, steps=400, rng=g),
}
out = {"peel": [], "circ": []}
for sa in SA:
    for grp, meths, needs_rng in [("peel", peel_methods, False), ("circ", circ_methods, True)]:
        row = dict(sa=sa, m=m, rho=float(np.sqrt(h * sa ** 2 + se ** 2) / q))
        for name, fn in meths.items():
            ok = 0
            for t in range(TR):
                g = np.random.default_rng(t)
                A, b, s = reduced_lwe(n, q, h, m, sa, se, g)
                sc = fn(A, b, g) if needs_rng else fn(A, b)
                ok += evaluate(sc, s, h)["exact"]
            lo, hi = clopper_pearson(ok, TR)
            row[name] = ok / TR; row[name + "__ci"] = [round(lo, 3), round(hi, 3)]
        out[grp].append(row); print(grp, sa, {k: v for k, v in row.items() if "__ci" not in k and k not in ("sa", "m")}, flush=True)
    json.dump(out, open("res_ablation.json", "w"), indent=1)
print("DONE")
