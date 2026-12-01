"""Revision E6: cruel-bit experiment, 100 trials + Clopper-Pearson CIs.
Addresses Comment 2 (One Cruel Bit) and Comment 5 (trials)."""
import numpy as np, pickle, json
from exp_bkz_common import sample
from lwe import *; from theory import *
from stats import clopper_pearson
q=3329; d=pickle.load(open("bkz_n80_w25.pkl","rb")); h=6; m=4000; TR=100
cruel=np.arange(9); cool=np.arange(12,80); res=[]
for k in [0,1,2,3]:
    cnt={x:0 for x in ["SIN","PEEL","CIRC"]}; preds={"pred_SIN":[],"pred_PEEL":[]}
    for t in range(TR):
        rng=np.random.default_rng(5000+t)
        s=np.zeros(80,dtype=np.int64); s[rng.choice(cruel,k,replace=False)]=1; s[rng.choice(cool,h-k,replace=False)]=1
        A,b,E=sample(d,s,rng); A,b=A[:m],b[:m]; S=np.where(s==1)[0]; phi,psi,sg=fourier_profile(A,q)
        cnt["SIN"]+=evaluate(attack_sin(A,b,q,h),s,h)["exact"]
        cnt["PEEL"]+=evaluate(attack_peel(A,b,q,h),s,h)["exact"]
        cnt["CIRC"]+=evaluate(attack_circ(A,b,q,h,init="score",rng=rng),s,h)["exact"]
        preds["pred_SIN"].append(predicted_general(m,phi,psi,sg,E.std(),q,S))
        preds["pred_PEEL"].append(predicted_general(m,phi,psi,sg,E.std(),q,S,peel=True,trials=200))
    row=dict(k=k,h=h,m=m,trials=TR)
    for x in cnt:
        lo,hi=clopper_pearson(cnt[x],TR); row[x]=cnt[x]/TR; row[x+"_lo"]=lo; row[x+"_hi"]=hi
    for p in preds: row[p]=float(np.mean(preds[p]))
    res.append(row); print(json.dumps({k2:(round(v,3) if isinstance(v,float) else v) for k2,v in row.items()}),flush=True)
json.dump(res,open("res_cruel2.json","w"),indent=1)
print("DONE")
