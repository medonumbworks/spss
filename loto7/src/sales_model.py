#!/usr/bin/env python3
"""Forecast of combinations sold in the coming draws: regression of log sales on trend, weekday, jackpot level and holiday type; 2024-2026."""
import pandas as pd, numpy as np, datetime as dt, json
d=pd.read_csv('data/pools.csv'); d=d[d.sales.notna()].copy(); d['D']=pd.to_datetime(d.date)
def easter(y):
    a=y%19;b=y//100;c=y%100;d_=b//4;e=b%4;f=(b+8)//25;g=(b-f+1)//3;h=(19*a+b-d_-g+15)%30;i=c//4;k=c%4;l=(32+2*e+2*i-h-k)%7;m=(a+11*h+22*l)//451;mo=(h+l-7*m+114)//31;da=(h+l-7*m+114)%31+1
    return dt.date(y,mo,da)
def hol(y):
    E=easter(y); return {dt.date(y,1,1),dt.date(y,1,6),E,E+dt.timedelta(1),dt.date(y,5,1),dt.date(y,5,30),E+dt.timedelta(60),dt.date(y,6,22),dt.date(y,8,5),dt.date(y,8,15),dt.date(y,11,1),dt.date(y,11,18),dt.date(y,12,25),dt.date(y,12,26)}
H=set().union(*[hol(y) for y in range(2023,2028)])
def feats(day):
    prev=day-dt.timedelta(3 if day.weekday()==5 else 4); span=[prev+dt.timedelta(i) for i in range(1,(day-prev).days+1)]
    nh=sum(1 for x in span if x in H and x.weekday()!=6)           # holidays (not Sundays) in the sales window
    return dict(sat=float(day.weekday()==5), t=(day-dt.date(2024,1,1)).days/365.25, onhol=float(day in H), nh=float(nh), eve=float(day.month==12 and day.day>=29))
X=pd.DataFrame([feats(x.date()) for x in d.D],index=d.index)
# jackpot level: accumulated fund since the last win (million EUR above guarantee) where known; use indicator of a >1.3M jackpot from pool simulation
u=d.u.values; J=np.zeros(len(d)); acc=np.nan
for i,(w,x) in enumerate(zip(d.w7.values,u)):
    J[i]=acc; acc=(0 if w>0 else acc+36*x if acc==acc else np.nan)
acc_known=pd.Series(J,index=d.index); X['jp']=np.clip((acc_known.fillna(500000)-1e6)/1e6,0,1)
X['one']=1.0; y=np.log(d.sales.values); A=X[['one','sat','t','onhol','nh','eve','jp']].values; w=np.ones(len(y))
be,res,rk,sv=np.linalg.lstsq(A,y,rcond=None); r=y-A@be; s=np.sqrt((r**2).sum()/(len(y)-A.shape[1])); cov=np.linalg.inv(A.T@A)*s**2
print("coefficients (log sales):",{k:(round(b,4),round(float(np.sqrt(cov[i,i])),4)) for i,(k,b) in enumerate(zip(X.columns[[X.columns.get_loc(c) for c in ['one','sat','t','onhol','nh','eve','jp']]],be))}," residual sd",round(s,4))
rec=r[-40:].mean(); print("mean residual of the last 40 draws",round(rec,4))
out={}
for day in (dt.date(2026,12,26),dt.date(2026,12,30),dt.date(2027,1,2),dt.date(2027,1,6),dt.date(2027,1,9),dt.date(2027,1,13)):
    f=feats(day); a=np.array([1,f['sat'],f['t'],f['onhol'],f['nh'],f['eve'],0]); m=a@be+0.5*rec; sd=np.sqrt(s**2+a@cov@a); out[str(day)]=dict(weekday=day.strftime('%a'),sales=round(float(np.exp(m))),lo=round(float(np.exp(m-1.645*sd))),hi=round(float(np.exp(m+1.645*sd))),holidays_in_window=f['nh'],draw_on_holiday=f['onhol'])
    print(day,out[str(day)])
chk=d[(X.nh>0)]; print("holiday draws: observed / fitted"); print("; ".join(f"{a} {b/1000:.0f}/{np.exp(c)/1000:.0f}" for a,b,c in zip(chk.date,chk.sales,(A@be)[X.nh>0])))
json.dump(out,open('results/sales_forecast.json','w'),indent=1)
