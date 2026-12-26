#!/usr/bin/env python3
"""Reconstruct the prize fund per draw and test the pool rules (split, 6+1 roll-over, 50,000 floor, jackpot cap)."""
import pandas as pd, numpy as np, sys, json
T=["7","6+1","6","5+1","5","4+1","4","3+1","0+1"]; SH={"7":40,"6+1":10,"6":13,"5+1":3,"5":10,"4+1":3,"4":14,"3+1":7}
d=pd.read_csv('data/winners.csv').sort_values('date').reset_index(drop=True)
for k in T: d['P'+k]=d['w'+k]*d['p'+k]
# best estimate of 1 % of the fund: tier 5 has 10 % and large payouts, combine 5+1,5 and 6 (rounded to a cent per winner)
def unit(r):
    num=den=0.0
    groups=[(("6",),13),(("5+1",),3),(("5",),10),(("4+1",),3),(("4",),14),(("3+1",),7)]
    if r['w6']==0: groups[0:2]=[(("5+1",),16)]                                   # empty tier 6 falls to 5+1
    elif r['w5+1']>0 and abs(r['p6']-r['p5+1'])<0.006: groups[0:2]=[(("6","5+1"),16)]   # a higher tier never pays less: pools merged
    if r['w4+1']>0 and r['w4']>0 and abs(r['p4+1']-r['p4'])<0.006:
        i=[g[0] for g in groups].index(("4+1",)); groups[i:i+2]=[(("4+1","4"),17)]
    for ks,sh in groups:
        w=sum(r['w'+k] for k in ks)
        if w==0: continue
        u=sum(r['P'+k] for k in ks)/sh; se=w*0.0029/sh        # rounding error (uniform +-0.005) of the pool
        num+=u/se**2; den+=1/se**2
    return num/den if den else np.nan
d['u']=d.apply(unit,axis=1)
d['sales']=(100*d.u+d['w0+1'])/0.495      # combinations sold: fund = 0.495*S - payouts of tier 0+1
d['dow']=pd.to_datetime(d.date).dt.dayofweek; d['ym']=d.date.str[:7]
d.to_csv('data/pools.csv',index=False)
print("draws",len(d),"with fund",d.u.notna().sum(),"missing",d[d.u.isna()].date.tolist())
# test 1: residual of each tier against the split
for k in ("6","5+1","5","4+1","4","3+1"):
    mg=((k in("6","5+1"))&(d.w6>0)&(d['w5+1']>0)&((d.p6-d['p5+1']).abs()<0.006))|((k in("4+1","4"))&((d['p4+1']-d.p4).abs()<0.006))   # merged pools, checked separately
    m=(d['w'+k]>0)&d.u.notna()&~mg; sh=np.where((k=="5+1")&(d.w6==0),16,SH[k])
    r=(d['p'+k]-sh*d.u/d['w'+k])[m]; print(f"tier {k:4s} draws {m.sum():4d} max |payout-share/winners| = {r.abs().max():.4f} EUR, median {r.abs().median():.4f}")
for a,b,sh in (("6","5+1",16),("4+1","4",17)):
    for _,r in d[(d['w'+a]>0)&(d['w'+b]>0)&((d['p'+a]-d['p'+b]).abs()<0.006)].iterrows():
        print(f"merged pools {a} and {b} on {r.date}: paid {r['p'+a]:.2f}, predicted {sh*r.u/(r['w'+a]+r['w'+b]):.2f}")
# test 2: 6+1 pool = max(50000, 10 % shares accumulated since the last 6+1 winner)
acc=None; rows=[]
for _,r in d.iterrows():
    if acc is not None: acc+=10*r.u if r.u==r.u else 0
    if r['w6+1']>0:
        pool=r['w6+1']*r['p6+1']; rows.append((r.date,int(r['round']),int(r['w6+1']),round(pool,2),None if acc is None else round(acc,2),None if acc is None else round(pool-max(5e4,acc),2)))
        acc=0.0
    if r['w7']>0: rows.append((r.date,int(r['round']),'JACKPOT',r['w7']*r['p7'],None,None))
print("date round winners pool accumulated(10% shares) difference_to_max(50000,acc)"); 
for x in rows: print(*x)
print("accumulated 6+1 fund after the last draw:",round(acc,2))
