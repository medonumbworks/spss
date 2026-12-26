import numpy as np, sys
from math import comb
NC=comb(35,7); NM=["P50_61","net61","net6","net51","net5","net41","net4","net31","net01","net7","popularity"]
f=np.fromfile(sys.argv[1],dtype=np.float32).reshape(11,NC); A={k:f[i].astype(float) for i,k in enumerate(NM)}
net=sum(A[k] for k in NM if k.startswith('net')); w1=A['P50_61']
def unrank(r):
    t=[]
    for k in range(7,0,-1):
        x=k-1
        while comb(x+1,k)<=r: x+=1
        t.append(x+1); r-=comb(x,k)
    return sorted(t)
q=[0,.001,.01,.1,.5,.9,.99,.999,1]
for n,a in (("popularity",A['popularity']),("P50_61 x1e7",w1*1e7),("net per ticket",net),("net without 7",net-A['net7']),("net lower tiers (6..3+1)",sum(A[k] for k in ("net6","net51","net5","net41","net4","net31")))): print(f"{n:26s} mean {a.mean():.4f} quantiles",np.round(np.quantile(a,q),4))
print("corr(P50_61, net)",np.corrcoef(w1,net)[0,1],"corr(-popularity)",np.corrcoef(-A['popularity'],w1)[0,1])
o=np.argsort(-w1)[:15]; print("best by P50_61"); [print("  ",unrank(int(r)),f"P50_61 {w1[r]*1e7:.3f}e-7 net {net[r]:.4f} pop {A['popularity'][r]:.3f}") for r in o]
o=np.argsort(-net)[:15]; print("best by net"); [print("  ",unrank(int(r)),f"P50_61 {w1[r]*1e7:.3f}e-7 net {net[r]:.4f} pop {A['popularity'][r]:.3f}") for r in o]
