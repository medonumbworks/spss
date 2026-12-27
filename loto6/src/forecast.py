#!/usr/bin/env python3
"""Forecast of u (sales) for the next draw: compare simple rules on the past, one step ahead."""
import sys; sys.path.insert(0,'src'); from crowdfit import *
d,D,W,u=load(); n=len(u); R={}
for k in (1,2,4,6,8,12,20,40): R[f'mean of last {k}']=np.array([u[i-k:i].mean() if i>=60 else np.nan for i in range(n)])
for a in (.1,.2,.3,.5):
    s=u[:10].mean(); o=[]
    for x in u: o.append(s); s+=a*(x-s)
    R[f'smoothing {a}']=np.array(o)
for k,f in sorted(R.items(),key=lambda kv:np.nanmean(np.log(u[60:]/kv[1][60:])**2)): print(f"{k:16s} rms log error {np.sqrt(np.nanmean(np.log(u[60:]/f[60:])**2)):.4f}")
md=d.date.str[5:]; i=[k for k in range(n) if '12-26'<=md[k]<='12-31']; print("draws 26-31 Dec:",[(d.date[k],round(u[k]),"previous 8: %.0f"%u[k-8:k].mean()) for k in i])
s=u[-8:].mean(); print("next draw: mean of last 8 = %.0f, last 4 = %.0f; combinations sold about %.0f"%(s,u[-4:].mean(),s*178))
