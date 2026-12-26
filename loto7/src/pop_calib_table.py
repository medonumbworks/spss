import json, numpy as np
T=["6+1","6","5+1","5","4+1","4","3+1","0+1"]
print("held-out draws only (3 folds). score = NB log-likelihood; slope of log(observed/uniform) on log(predicted/uniform): 1 = calibrated, <1 = over-confident")
for e in ("0.02","0.1","0.2","0.3","0.4"):
    J=[json.load(open(f"results/popcv/calib_e{e}_f{f}.json")) for f in range(3)]
    P=np.concatenate([np.array(j['pred']) for j in J]); O=np.concatenate([np.array(j['obs']) for j in J]); M=np.concatenate([np.array(j['mu0']) for j in J]); sc=sum(j['test'][0] for j in J)
    s=[]
    for k in range(1,8):
        w=M[:,k]; x=P[:,k]-np.average(P[:,k],weights=w); y=O[:,k]-np.average(O[:,k],weights=w); b=(w*x*y).sum()/(w*x*x).sum(); r=y-b*x; se=np.sqrt((w*w*x*x*r*r).sum())/(w*x*x).sum(); s.append(f"{T[k]} {b:.2f}+-{se:.2f}")
    print(f"eps {e}: score {sc:.1f}  slopes "+"  ".join(s))
J=[json.load(open(f"results/popcv/calib_e0.02_f{f}.json")) for f in range(3)]; P=np.concatenate([np.array(j['pred']) for j in J]); O=np.concatenate([np.array(j['obs']) for j in J]); M=np.concatenate([np.array(j['mu0']) for j in J])
print("held-out draws grouped by predicted popularity (eps 0.02): mean predicted / mean observed ratio to a uniform crowd, per fifth of the draws")
for k in (1,2,3,4,5,6,7):
    q=np.argsort(P[:,k]); g=np.array_split(q,5); print(f"  {T[k]:4s} "+"  ".join(f"{(np.exp(P[i,k])*M[i,k]).sum()/M[i,k].sum():.2f}/{(np.exp(O[i,k])*(M[i,k]+.5)-.5).sum()/M[i,k].sum():.2f}" for i in g))
print("most unpopular held-out draws (sum over tiers 5+1, 5, 4+1, 4 weighted by expected winners): predicted / observed ratio, by share of draws")
for share in (0.03,0.05,0.10,0.20):
    out=[]
    for k in (2,3,4,5,6,7):
        n=int(round(share*len(P))); i=np.argsort(P[:,k])[:n]; pr=(np.exp(P[i,k])*M[i,k]).sum(); ob=((np.exp(O[i,k])*(M[i,k]+.5)-.5)).sum(); m=M[i,k].sum(); out.append(f"{T[k]} {pr/m:.2f}/{ob/m:.2f}(±{np.sqrt(max(ob,1)*(1+0.02*pr/n))/m:.2f})")
    print(f"  lowest {share:.0%} ({n} draws): "+"  ".join(out))
