"""MC14: end-to-end computational cost accounting."""
import numpy as np, json, pickle, time, tracemalloc
from exp_bkz_common import sample
from lwe import sparse_binary_secret, evaluate, ATTACKS
q = 3329
res = []
for w in [10, 25, 60]:
    d = pickle.load(open(f"bkz_n80_w{w}.pkl", "rb"))
    nblocks = len(d["blocks"])
    raw_per_block = 80  # each reduced block starts from an 80xn random sub-matrix
    raw_samples = nblocks * raw_per_block
    reduced_samples = sum(len(bl[1]) for bl in d["blocks"])
    reuse = reduced_samples / raw_samples
    bkz_time = d["time"]
    # recovery time + memory for each method at m=8000
    rng = np.random.default_rng(0); s = sparse_binary_secret(80, 6, rng)
    A, b, E = sample(d, s, rng); A, b = A[:8000], b[:8000]
    times = {}
    for meth in ["SCORE", "PEEL", "SCORE+CIRC"]:
        t0 = time.time()
        for _ in range(5): ATTACKS[meth](A, b, q, 6, rng=np.random.default_rng(1))
        times[meth] = (time.time() - t0) / 5
    tracemalloc.start()
    ATTACKS["PEEL"](A, b, q, 6)
    peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    res.append(dict(w=w, raw_samples=raw_samples, reduced_samples=reduced_samples,
                    reuse_factor=round(reuse, 2), bkz_time_s=round(bkz_time, 1),
                    recovery_time_s={k: round(v, 3) for k, v in times.items()},
                    peak_mem_MB_PEEL=round(peak, 1)))
    print(json.dumps(res[-1]), flush=True)
json.dump(res, open("res_cost.json", "w"), indent=1)
print("DONE")
