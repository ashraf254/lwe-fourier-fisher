import numpy as np, json, time
from lwe import *
n,q,h,se=64,3329,6,3.0
res=[]
cfg=[("MLP",sa,m,5,dict(epochs=20)) for sa in [400,500,600,650,700] for m in [2000,8000]]
cfg+=[("TRF",sa,4000,3,dict(epochs=8)) for sa in [300,400,500]]
for meth,sa,m,TR,kw in cfg:
    ok=[];rk=[];t0=time.time()
    for t in range(TR):
        rng=np.random.default_rng(1000*t+7); A,b,s=reduced_lwe(n,q,h,m,sa,se,rng)
        r=evaluate(ATTACKS[meth](A,b,q,h,seed=t,**kw),s,h); ok.append(r["exact"]); rk.append(r["worst_rank"])
    row=dict(method=meth,sa=sa,m=m,trials=TR,success=float(np.mean(ok)),median_rank=float(np.median(rk)),sec_per_run=(time.time()-t0)/TR)
    res.append(row); print(json.dumps(row),flush=True); json.dump(res,open("res_nn.json","w"),indent=1)
