"""Real BKZ at n=128 (CPU), to validate large-n on REAL reduced data (not synthetic).
Generates reduced blocks once per w, then pushes fresh secrets through them."""
import numpy as np, json, time, pickle, os
from fpylll import IntegerMatrix, LLL, BKZ
from lwe import center, sparse_binary_secret, evaluate, ATTACKS
from theory import fourier_profile, predicted_general
from stats import clopper_pearson

n, q, beta, se, M = 128, 3329, 20, 3.0, 4000
def reduce_block(A_sub, w):
    k = n
    B = np.zeros((k+n, k+n), dtype=np.int64)
    B[:k,:k] = w*np.eye(k, dtype=np.int64); B[:k,k:] = A_sub; B[k:,k:] = q*np.eye(n, dtype=np.int64)
    Mx = IntegerMatrix.from_matrix(B.tolist()); LLL.reduction(Mx)
    BKZ.reduction(Mx, BKZ.Param(block_size=beta, max_loops=2, flags=BKZ.MAX_LOOPS|BKZ.AUTO_ABORT), float_type="ld")
    R = np.array([[Mx[i,j] for j in range(k)] for i in range(k+n)]) // w
    Ar = np.array([[Mx[i,j] for j in range(k,k+n)] for i in range(k+n)])
    keep = np.any(R != 0, axis=1)
    return R[keep], center(Ar[keep], q)

def build(w, seed):
    fn = f"bkz128_w{w}.pkl"
    if os.path.exists(fn): return pickle.load(open(fn,"rb"))
    rng = np.random.default_rng(seed); blocks=[]; tot=0; t0=time.time()
    while tot < M:
        A_sub = rng.integers(0, q, size=(n, n)); R, Ar = reduce_block(A_sub, w)
        blocks.append((A_sub, R, Ar)); tot += len(R)
        if time.time()-t0 > 1500: break   # safety cap 25 min/w
    data = dict(blocks=blocks, time=time.time()-t0); pickle.dump(data, open(fn,"wb")); return data

def sample(data, s, rng):
    A,b=[],[]
    for A_sub,R,Ar in data["blocks"]:
        e = np.rint(rng.normal(0,se,len(A_sub))).astype(np.int64)
        A.append(Ar); b.append(center(R @ np.mod(A_sub@s+e,q), q))
    return np.vstack(A)[:M], np.concatenate(b)[:M]

res=[]
for w in [20, 40]:
    data = build(w, w); nb=len(data["blocks"]); got=sum(len(bl[1]) for bl in data["blocks"])
    print(f"w={w}: {nb} blocks, {got} reduced samples, {data['time']:.0f}s", flush=True)
    for h in [6, 10]:
        cnt={k:0 for k in ["SCORE","PEEL","SCORE+CIRC"]}; preds=[]; TR=15
        for t in range(TR):
            rng=np.random.default_rng(700+t); s=sparse_binary_secret(n,h,rng); A,b=sample(data,s,rng)
            S=np.where(s==1)[0]; phi,psi,sg=fourier_profile(A,q)
            for meth in cnt: cnt[meth]+=evaluate(ATTACKS[meth](A,b,q,h,rng=rng),s,h)["exact"]
            preds.append(predicted_general(M,phi,psi,sg,se,q,S,peel=True,trials=150))
        sa_est=A.std(); sz=np.sqrt(h*sa_est**2+se**2); row=dict(n=n,w=w,h=h,rho=float(sz/q),m=M,reduced=int(got),trials=TR)
        for k in cnt:
            lo,hi=clopper_pearson(cnt[k],TR); row[k]=cnt[k]/TR; row[k+"_ci"]=[round(lo,2),round(hi,2)]
        row["pred_PEEL"]=float(np.mean(preds))
        res.append(row); print(json.dumps(row),flush=True); json.dump(res,open("res_bkz128.json","w"),indent=1)
print("DONE")
