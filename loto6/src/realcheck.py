#!/usr/bin/env python3
"""Real payouts: what the plan's tickets would have been paid in the 309 published draws, against the average ticket (exact expectation over all tickets, per draw). Winners' numbers barely change by one more winner, so the published amounts are used as they are."""
import sys; sys.path.insert(0,'src'); from crowdfit import *
d,D,W,u=load(); T=np.loadtxt('final/plan.txt',dtype=int)-1; X=np.zeros((len(D),45),int); X[np.arange(len(D))[:,None],D]=1; Y=np.zeros((20,45),int); Y[np.arange(20)[:,None],T]=1; H=X@Y.T
for k,c,cnt in ((3,'p3',182780),(4,'p4',11115)):
    n=(H==k).sum(1); g=(n*d[c].values).sum(); print(f"{k} hits: plan {n.sum()} times (expected {len(D)*20*cnt/N6:.1f}), mean published prize when the plan hit {g/n.sum():.3f} EUR, mean over all draws {d[c].mean():.3f} EUR, ratio {g/n.sum()/d[c].mean():.3f}")
print("5 hits:",int((H==5).sum()),"expected %.2f"%(len(D)*20*234/N6),"6 hits:",int((H==6).sum()))
rng=np.random.default_rng(1); r=[]
for _ in range(4000):
    Z=np.zeros((20,45),int); 
    for t in range(20): Z[t,rng.choice(45,6,replace=False)]=1
    h=X@Z.T; n=(h==3).sum(1); r.append((n*d.p3.values).sum()/n.sum()/d.p3.mean())
r=np.array(r); print("same ratio for 4000 random sets of 20: mean %.3f sd %.3f, max %.3f"%(r.mean(),r.std(),r.max()))
def net1(J): return 56285+.7*(J-70000)
o=json.load(open('results/final_table.json'))
for k in ('plan','random'): z=o[k]; need=(5-(z['net']-z['parts']['6']))*N6/20; print(f"break-even {k}: net jackpot {need:,.0f}, before tax {(need-56285)/.7+70000:,.0f} EUR (alone, sales unchanged)")
