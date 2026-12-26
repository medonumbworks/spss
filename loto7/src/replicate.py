#!/usr/bin/env python3
"""Replication of the 'few repeats between consecutive draws' anomaly on the older 7/39 game and on Loto 6/45 (LotteryExtreme month lists)."""
import re, glob, sys, collections
import numpy as np, pandas as pd
from math import comb
from scipy.stats import binom, norm
CACHE=sys.argv[1]
def parse(g):
    rows=[]
    for fn in sorted(glob.glob(f"{CACHE}/{g}_*.html")):
        t=open(fn,encoding="utf-8",errors="replace").read()
        for m in re.finditer(r"&nbsp;\s*(\d\d)\.(\d\d)\.(\d{4})[^<]*?(?:\((\d+)\))?[^<]*(?:<a [^>]*>[^<]*</a>)?\s*</tr>.*?<ul class='displayball'[^>]*>(.*?)</ul>",t,re.S):
            rows.append((f"{m[3]}-{m[2]}-{m[1]}",int(m[4] or 0),tuple(int(x) for x in re.findall(r"<li>\s*(\d+)",m[5]))))
    return sorted(set(rows))
def analyse(name,D,V,k,x3):
    n=len(D); ov=np.array([len(set(D[i][1])&set(D[i-1][1])) for i in range(1,n)]); p=np.array([comb(k,j)*comb(V-k,k-j)/comb(V,k) for j in range(k+1)])
    m=k*k/V; v=k*(k/V)*(1-k/V)*(V-k)/(V-1); tail=p[x3:].sum(); c=int((ov>=x3).sum())
    print(f"{name}: {n} draws {D[0][0]}..{D[-1][0]}; >={x3} shared {c} expected {tail*len(ov):.1f}, P(<=) {binom.cdf(c,len(ov),tail):.4f}; mean {ov.mean():.3f} (fair {m:.3f}, z {(ov.mean()-m)/np.sqrt(v/len(ov)):+.2f}); variance {ov.var():.3f} (fair {v:.3f}, z {(ov.var()/v-1)*np.sqrt(len(ov)/2):+.2f})")
    print("   histogram",np.bincount(ov,minlength=k+1).tolist(),"expected",[round(float(x*len(ov)),1) for x in p])
    return ov,p
def clean(rows,k,V):
    out=[]; drop=[]
    for i,(d,r,t) in enumerate(rows):
        if len(t)<k or len(set(t[:k]))<k or max(t)>V: drop.append((d,r,t)); continue
        s=sorted(t[:k])
        if out and out[-1][1]==s: drop.append((d,r,"same numbers as previous row")); continue
        out.append((d,s))
    return out,drop
if __name__=="__main__":
    for g,V,k,x3 in (("l7",39,7,3),("l6",45,6,2)):
        rows=parse(g); D,drop=clean(rows,k,V); wd=collections.Counter(pd.Timestamp(d).day_name()[:3] for d,_ in D); gap=collections.Counter((pd.Timestamp(D[i][0])-pd.Timestamp(D[i-1][0])).days for i in range(1,len(D)))
        print(f"=== {g}: rows {len(rows)}, used {len(D)}, dropped {len(drop)} {drop[:4]}; weekdays {dict(wd)}; day gaps {dict(gap.most_common(6))}")
        cnt=np.bincount([x for _,s in D for x in s],minlength=V+1)[1:]; e=len(D)*k/V; print("   uniformity chi2 (corrected) %.1f on %d df"%((((cnt-e)**2)/(e*(1-k/V))).sum()*(V-1)/V,V-1))
        for a,b in (("0000","9999"),("0000","2009-12-31"),("2010-01-01","2013-12-31"),("2014-01-01","2018-10-10"),("2018-10-10","9999")):
            E=[x for x in D if a<=x[0]<=b]
            if len(E)>100: analyse(f"{g} {a[:7]}..{b[:7]}",E,V,k,x3)
        if g=='l6': analyse('l6 all, >=3 shared',D,V,k,3)
