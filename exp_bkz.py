"""E5: validation on real BKZ-reduced LWE (n=80, q=3329 = Kyber modulus).
Reduced matrices are generated once per weight w; for every trial a fresh secret
and fresh error are drawn and pushed through the same R:  b' = R (A_sub s + e) mod q."""
import numpy as np, json, time, sys, pickle, os
from lwe import center, sparse_binary_secret, evaluate, ATTACKS
from bkz_reduce import reduce_block
from theory import snr, predicted_success

n, q, beta, se, M = 80, 3329, 20, 3.0, 8000
WS = [10, 25, 60]
HS = [4, 8, 12, 16]
MS = [1000, 2000, 4000, 8000]
TR = 10

def build(w, seed):
    fn = f"bkz_n{n}_w{w}.pkl"
    if os.path.exists(fn): return pickle.load(open(fn, "rb"))
    rng = np.random.default_rng(seed); blocks = []; tot = 0; t0 = time.time()
    while tot < M:
        A_sub = rng.integers(0, q, size=(n, n))
        R, Ar = reduce_block(A_sub, q, w, beta)
        blocks.append((A_sub, R, center(Ar, q))); tot += len(R)
    data = dict(blocks=blocks, time=time.time() - t0)
    pickle.dump(data, open(fn, "wb")); return data

def sample(data, s, rng):
    A, b, E = [], [], []
    for A_sub, R, Ar in data["blocks"]:
        e = np.rint(rng.normal(0, se, len(A_sub))).astype(np.int64)
        A.append(Ar); b.append(center(R @ np.mod(A_sub @ s + e, q), q)); E.append(R @ e)
    return np.vstack(A)[:M], np.concatenate(b)[:M], np.concatenate(E)[:M]

res = []
for w in WS:
    data = build(w, w)
    print(f"w={w} reduction time {data['time']:.0f}s", flush=True)
    for h in HS:
        rows = {m: dict(w=w, h=h, m=m) for m in MS}
        stats = []
        for t in range(TR):
            rng = np.random.default_rng(100 + t)
            s = sparse_binary_secret(n, h, rng)
            A, b, E = sample(data, s, rng)
            stats.append((A.std(), E.std()))
            for m in MS:
                for meth in ["LIN", "SCORE", "SCORE+CIRC"]:
                    r = evaluate(ATTACKS[meth](A[:m], b[:m], q, h, rng=rng), s, h)
                    rows[m].setdefault(meth, []).append(r["exact"])
        sa, sep = np.mean(stats, 0)
        sz = np.sqrt(h * sa ** 2 + sep ** 2)
        for m in MS:
            row = rows[m]
            for k in ["LIN", "SCORE", "SCORE+CIRC"]: row[k] = float(np.mean(row[k]))
            row.update(sigma_a=float(sa), sigma_e=float(sep), rho=float(sz / q))
            for th in ["LIN", "SCORE"]:
                row["pred_" + th] = predicted_success(snr(th, m, sa, q, sz), n, h)
            res.append(row); print(json.dumps(row), flush=True)
        json.dump(res, open("res_bkz.json", "w"), indent=1)
