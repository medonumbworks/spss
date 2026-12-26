#!/usr/bin/env python3
"""State of the pools for the coming draws (rule verified in pool_rule.txt) and scenario parameters for econ.c; prints and stores results/scenarios.json"""
import json, math, datetime as dt
F=json.load(open('results/sales_forecast.json')); NC=6724520; k=(0.495-296010/NC)/100; carry=83610.95; acc=155764.29; RL=3.26
out={}; surv=1.0; p61=lambda S: 1-math.exp(-S*7/NC)      # P(at least one 6+1 winner), average ticket popularity
c=carry; a=acc
for d,f in F.items():
    S=f['sales']; u=k*S; pool=max(5e4,c+10*u); a+=36*u
    out[d]=dict(S=S,lo=f['lo'],hi=f['hi'],u=round(u,2),P61=round(pool),P61_if_won=round(max(5e4,10*u)),p_pool_unwon_before=round(surv,3),J=round(max(1e6,min(2e6,a))),NL=round(S/RL),acc=round(a)); surv*=1-p61(S); c=pool
u=k*155000; n1=math.ceil((1e6-acc)/(36*u)); n2=math.ceil((2e6-acc)/(36*u)); pw=1-math.exp(-155000/NC)
start=dt.date(2026,12,26); D=[start]; 
while len(D)<n2: x=D[-1]; D.append(x+dt.timedelta(days=4 if x.weekday()==5 else 3))
info=dict(mean_sales=155000,draws_to_1M=n1,date_1M=str(D[n1-1]),p_unwon_1M=round((1-pw)**(n1-1),3),draws_to_2M=n2,date_2M=str(D[n2-1]),p_unwon_2M=round((1-pw)**(n2-1),3))
for k_,v in out.items(): print(k_,v)
print(info); json.dump(dict(draws=out,cap=info),open('results/scenarios.json','w'),indent=1)
