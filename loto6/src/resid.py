#!/usr/bin/env python3
"""What is left in the held-out residuals log(observed/predicted) of tier 3?  Correlation with features of the drawn numbers and of the calendar. usage: resid.py file name tau taub eps"""
import sys; sys.path.insert(0,'src'); from crowdfit import *
f,name,tau,taub,eps=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),(None if sys.argv[5]=='None' else float(sys.argv[5]))
d,D,W,u=load(); mu=np.zeros((len(u),3))
for l in open(f):
    r=json.loads(l)
    if (r['name'],r['tau'],r['taub'],r['eps'])==(name,tau,taub,eps): mu[r['idx']]=r['mu']
z=np.log(W[:,0]/mu[:,0]); z4=np.log(W[:,1]/mu[:,1]); n=D+1; pred=np.log(mu[:,0]/(178*u*P0[0]))
al=pd.read_csv('data/draws.csv'); pos={a:i for i,a in enumerate(al.date)}; X=np.zeros((len(al),45)); 
for k in range(1,7): X[np.arange(len(al)),al[f'n{k}'].values-1]=1
i0=np.array([pos[a] for a in d.date]); prev=np.array([X[i-1][D[k]].sum() for k,i in enumerate(i0)]); last10=np.array([X[i-10:i].sum(0)[D[k]].sum() for k,i in enumerate(i0)]); last50=np.array([X[i-50:i].sum(0)[D[k]].sum() for k,i in enumerate(i0)])
dt=pd.to_datetime(d.date); g=np.diff(n,axis=1)
F=dict(pred=pred,pred2=(pred-pred.mean())**2,time=np.arange(len(u)),sunday=(dt.dt.dayofweek==6).astype(float).values,logu=np.log(u),prev=prev,last10=last10,last50=last50,sum=n.sum(1),low12=(n<=12).sum(1),low31=(n<=31).sum(1),low31sq=((n<=31).sum(1)-4.13)**2,all31=(n<=31).all(1)*1.,odd=(n%2).sum(1),adj=(g==1).sum(1),adj2=(g==1).sum(1)*((g==1).sum(1)-1),run3=((g[:,1:]==1)&(g[:,:-1]==1)).sum(1),maxgap=g.max(1),range=n[:,5]-n[:,0],same_last=np.array([sum(a%10==b%10 for i,a in enumerate(r) for b in r[i+1:]) for r in n]),same_dec=np.array([sum((a-1)//10==(b-1)//10 for i,a in enumerate(r) for b in r[i+1:]) for r in n]),mult5=(n%5==0).sum(1),mult7=(n%7==0).sum(1),month=dt.dt.month.values)
print("sd of residual tier 3 %.4f, tier 4 %.4f, correlation of the two %.2f; slope observed on predicted %.3f"%(z.std(),z4.std(),np.corrcoef(z,z4)[0,1],np.polyfit(pred,pred+z,1)[0]))
for k,v in sorted(F.items(),key=lambda kv:-abs(np.corrcoef(kv[1],z)[0,1])): c=np.corrcoef(np.asarray(v,float),z)[0,1]; print(f"   {k:10s} r {c:+.3f}  t {c*np.sqrt(len(z)-2)/np.sqrt(1-c*c):+.2f}")
o=np.argsort(pred); 
for a,b,s in ((0,15,'15 least popular'),(0,30,'30 least'),(30,90,'next 60'),(90,219,'middle'),(219,279,'60 popular'),(279,309,'30 most')): i=o[a:b]; print(f"   {s:17s} obs/pred tier 3 {W[i,0].sum()/mu[i,0].sum():.3f}  tier 4 {W[i,1].sum()/mu[i,1].sum():.3f}  tier 5 {W[i,2].sum()/mu[i,2].sum():.3f} (n5={int(W[i,2].sum())})   mean predicted rel. popularity {np.exp(pred[i]).mean():.2f}")
i=np.argsort(-abs(z))[:8]; print("   largest residuals",[(d.date[k],n[k].tolist(),round(z[k],2)) for k in i])
