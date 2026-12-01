import numpy as np, json
from lwe import *; from theory import *
r=json.load(open("res_phase.json"))
for x in r:
    ok=[]
    for t in range(10):
        rng=np.random.default_rng(1000*t+7); A,b,s=reduced_lwe(x['n'],x['q'],x['h'],x['m'],x['sa'],x['se'],rng)
        ok.append(evaluate(attack_peel(A,b,x['q'],x['h']),s,x['h'])["exact"])
    x["PEEL"]=float(np.mean(ok)); x["pred_PEEL"]=predicted_success_peel(x['m'],x['sa'],x['se'],x['q'],x['n'],x['h'])
json.dump(r,open("res_phase.json","w"),indent=1); print("done")
