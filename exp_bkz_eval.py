"""E5 (final): BKZ-reduced data, per-column theory (cool/cruel aware)."""
import numpy as np, json, pickle
from lwe import *; from theory import *
from exp_bkz_common import sample, n, q, se, M
WS=[10,25,60]; HS=[4,8,12,16]; MS=[1000,2000,4000,8000]; TR=10
res=[]
for w in WS:
    data=pickle.load(open(f"bkz_n{n}_w{w}.pkl","rb"))
    for h in HS:
        acc={m:{k:[] for k in ["LIN","SCORE","PEEL","SCORE+CIRC","pred_LIN_hom","pred_SCORE_hom","pred_SCORE_het","pred_LIN_het","pred_PEEL_het","SIN","pred_SIN_fourier","pred_PEEL_fourier"]} for m in MS}
        prof=[]
        for t in range(TR):
            rng=np.random.default_rng(100+t); s=sparse_binary_secret(n,h,rng)
            A,b,E=sample(data,s,rng); sig=A.std(0); sep=E.std(); S=np.where(s==1)[0]; prof.append(sig); phi,psi,sg=fourier_profile(A,q)
            for m in MS:
                for meth in ["LIN","SIN","SCORE","PEEL","SCORE+CIRC"]:
                    acc[m][meth].append(evaluate(ATTACKS[meth](A[:m],b[:m],q,h,rng=rng),s,h)["exact"])
                sa=A.std(); sz=np.sqrt(h*sa**2+sep**2)
                acc[m]["pred_LIN_hom"].append(predicted_success(snr("LIN",m,sa,q,sz),n,h,trials=1000))
                acc[m]["pred_SCORE_hom"].append(predicted_success(snr("SCORE",m,sa,q,sz),n,h,trials=1000))
                acc[m]["pred_SCORE_het"].append(predicted_success_het(m,sig,sep,q,S,trials=1000))
                acc[m]["pred_LIN_het"].append(predicted_success_het(m,sig,sep,q,S,method="LIN",trials=1000))
                acc[m]["pred_PEEL_het"].append(predicted_success_peel_het(m,sig,sep,q,S,trials=200))
                acc[m]["pred_SIN_fourier"].append(predicted_general(m,phi,psi,sg,sep,q,S))
                acc[m]["pred_PEEL_fourier"].append(predicted_general(m,phi,psi,sg,sep,q,S,peel=True,trials=200))
        for m in MS:
            row=dict(w=w,h=h,m=m,sigma_a=float(A.std()),sigma_e=float(sep),rho=float(np.sqrt(h*A.std()**2+sep**2)/q),
                     col_std_first8=float(np.mean(prof,0)[:8].mean()),col_std_rest=float(np.mean(prof,0)[8:].mean()))
            row.update({k:float(np.mean(v)) for k,v in acc[m].items()})
            res.append(row); print(json.dumps({k:(round(v,2) if isinstance(v,float) else v) for k,v in row.items()}),flush=True)
        json.dump(res,open("res_bkz.json","w"),indent=1)
    if w==WS[0]: pass
    phi,psi,sg=fourier_profile(np.vstack([bl[2] for bl in data["blocks"]]),q); json.dump(dict(sig=sg.tolist(),phi=phi.tolist(),psi=psi.tolist()),open(f"bkz_profile_w{w}.json","w"))
