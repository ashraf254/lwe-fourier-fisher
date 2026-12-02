import numpy as np, json
from lwe import reduced_lwe, center, evaluate, ATTACKS, attack_peel, attack_circ
from theory import snr, predicted_success
from attacks_ext import reduced_lwe_ternary, evaluate_ternary, attack_peel_ternary
from stats import clopper_pearson
Q=3329; se=3.0
# MC11 larger n (synthetic reduced), CPU
large=[]
for (n,h) in [(512,8),(512,16),(1024,8),(1024,16)]:
    sa=0.40*Q/np.sqrt(h); sz=np.sqrt(h*sa**2+se**2); row=dict(n=n,h=h,rho=0.40,sa=sa); TR=30
    for meth in ["SCORE","PEEL","CIRC"]:
        ok=0
        for t in range(TR):
            A,b,s=reduced_lwe(n,Q,h,16000,sa,se,np.random.default_rng(t))
            sc=attack_circ(A,b,Q,h,init="score",rng=np.random.default_rng(t)) if meth=="CIRC" else ATTACKS[meth](A,b,Q,h)
            ok+=evaluate(sc,s,h)["exact"]
        lo,hi=clopper_pearson(ok,TR); row[meth]=ok/TR; row[meth+"_ci"]=[round(lo,2),round(hi,2)]
    row["pred_SCORE"]=predicted_success(snr("SCORE",16000,sa,Q,sz),n,h)
    large.append(row); print("large",n,h,{k:row.get(k) for k in["SCORE","PEEL","CIRC","pred_SCORE"]},flush=True)
json.dump(large,open("res_mc11_large.json","w"),indent=1)
# ternary at n=128
tern=[]
for (n,sa,h) in [(128,400,6),(128,550,8),(128,650,8)]:
    ok=0;sup=0;TR=30
    for t in range(TR):
        A,b,s=reduced_lwe_ternary(n,Q,h,8000,sa,se,np.random.default_rng(t))
        r=evaluate_ternary(attack_peel_ternary(A,b,Q,h),s,h); ok+=r["exact"]; sup+=r["support_ok"]
    lo,hi=clopper_pearson(ok,TR)
    row=dict(n=n,sa=sa,h=h,rho=float(np.sqrt(h*sa**2+9)/Q),PEEL_t=ok/TR,PEEL_t_ci=[round(lo,2),round(hi,2)],support=sup/TR)
    tern.append(row); print("tern",row,flush=True)
json.dump(tern,open("res_mc11_tern128.json","w"),indent=1)
print("DONE")
