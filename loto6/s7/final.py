"""Final comparison: plan against random (24 random tickets + random system), mean over the 30 crowd models."""
import json,glob,numpy as np; from math import comb
N=comb(45,6); R=[json.loads(l) for f in sorted(glob.glob('s7/results/cand3_*.jsonl')) for l in open(f)]; P=[r for r in R if r['set']=='plan']; Q=[r for r in R if r['set']!='plan']; assert len(P)==30 and len(Q)==360; g=lambda X,z: float(np.mean([x[z] for x in X])); Z=np.load('/tmp/claude-0/s/825534497922/scratchpad/l6/tabT.npz')
t={'3':'v3','4':'v4','5':'v5','5+1':'v51','6':'v6'}; ran={k:24*float(Z[v].astype(float).mean())+g(Q,k) for k,v in t.items()}; pl={k:g(P,k) for k in t}; T3=lambda d:d['5']+d['5+1']+d['6']; pt=6445/N; al=float(Z['alone'].astype(float).mean())
for n,d in (('plan',pl),('random',ran)): print(n,{k:round(v,4) for k,v in d.items()},"net %.3f EUR of 7.75; top3 %.4f; given a top-3 hit %.0f EUR net, without the jackpot %.0f"%(sum(d.values()),T3(d),T3(d)/pt,(d['5']+d['5+1'])/pt))
a=np.array([T3(r) for r in P]); print("plan sd over models: top3 %.3f net %.3f; top3 ratio plan/random %.3f"%(a.std(),np.std([r['net'] for r in P]),T3(pl)/T3(ran))); print("P(>=100k) plan 1 in %.0f, random 1 in %.0f; alone %.4f / %.4f"%(N/31/g(P,'alone'),N/31/al,g(P,'alone'),al))
mn=lambda d: d['5']/(31*228/N); print("mean net per winning tier-5 ticket: plan %.0f, random %.0f"%(g(P,'mean5'),mn(ran)))
