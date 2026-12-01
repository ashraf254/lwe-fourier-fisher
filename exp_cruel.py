"""E6: secrets with exactly k cruel bits (BKZ data w=25: columns 0..8 are ~uniform)."""
import numpy as np, pickle, json
from exp_bkz_common import sample
from lwe import *; from theory import *
q=3329; d=pickle.load(open("bkz_n80_w25.pkl","rb")); h=6; m=4000; TR=20
cruel=np.arange(9); cool=np.arange(12,80)
res=[]
for k in [0,1,2,3]:
    acc={x:[] for x in ["SIN","PEEL","CIRC","pred_SIN","pred_PEEL"]}
    for t in range(TR):
        rng=np.random.default_rng(500+t)
        s=np.zeros(80,dtype=np.int64); s[rng.choice(cruel,k,replace=False)]=1; s[rng.choice(cool,h-k,replace=False)]=1
        A,b,E=sample(d,s,rng); A,b=A[:m],b[:m]; S=np.where(s==1)[0]; phi,psi,sg=fourier_profile(A,q)
        acc["SIN"].append(evaluate(attack_sin(A,b,q,h),s,h)["exact"])
        acc["PEEL"].append(evaluate(attack_peel(A,b,q,h),s,h)["exact"])
        acc["CIRC"].append(evaluate(attack_circ(A,b,q,h,init="score",rng=rng),s,h)["exact"])
        acc["pred_SIN"].append(predicted_general(m,phi,psi,sg,E.std(),q,S))
        acc["pred_PEEL"].append(predicted_general(m,phi,psi,sg,E.std(),q,S,peel=True,trials=200))
    row=dict(k=k,h=h,m=m,trials=TR,**{x:float(np.mean(v)) for x,v in acc.items()}); res.append(row); print(row,flush=True)
json.dump(res,open("res_cruel.json","w"),indent=1)
