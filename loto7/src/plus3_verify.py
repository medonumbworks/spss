"""Independent proof for plus3.py: a better triple would need three tickets each above (sum found - 2 x best single). List them with plain Python sets and try all triples; also the case without the overlap rule."""
import itertools, sys, numpy as np
SP=sys.argv[1]; f=np.memmap(f"{SP}/vT.bin",dtype=np.float32,mode='r',shape=(11,6724520)); ex=np.fromfile(f"{SP}/excl.bin",dtype=np.uint8)
P=[set(map(int,l.split()[1:])) for l in open('final/plan.txt')]; F=[[12,13,16,19,21,23,34],[9,10,11,22,23,24,26],[2,6,13,21,30,32,35]]
from math import comb
def unrank(r):
    t=[]
    for k in range(7,0,-1):
        x=k-1
        while comb(x+1,k)<=r: x+=1
        t.append(x+1); r-=comb(x,k)
    return tuple(sorted(t))
rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t)))
for lab,w in (("P50 of 6+1 (1e-6)",np.array(f[0],dtype=float)*1e6),("net of 7 and 6+1 (EUR)",np.array(f[1],dtype=float)+np.array(f[9]))):
    found=sum(w[rk(t)] for t in F); w=np.where(ex==0,w,-1); o=np.argsort(-w); mx=None; L=[]
    for r in o:
        if mx is not None and w[r]<found-2*mx: break
        t=unrank(int(r)); s=set(t)
        if all(len(s&p)<=2 for p in P):
            if mx is None: mx=w[r]
            L.append((w[r],t))
    best=max((a[0]+b[0]+c[0],a[1],b[1],c[1]) for a,b,c in itertools.combinations(L,3) if len(set(a[1])&set(b[1]))<=2 and len(set(a[1])&set(c[1]))<=2 and len(set(b[1])&set(c[1]))<=2)
    print(f"{lab}: found {found:.6f}; best single {mx:.6f}; tickets that could be in a better triple: {len(L)}; best of all their triples {best[0]:.6f} {best[1:]}  {'PASS' if abs(best[0]-found)<1e-6 else 'FAIL'}"); print("   without the overlap rule the three best allowed tickets give",round(float(w[o[:3]].sum()),6))
