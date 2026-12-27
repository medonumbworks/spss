#!/usr/bin/env python3
"""Do players avoid (or follow) the numbers of recent draws?  Regression of held-out residuals on the number of drawn numbers that also came up 1..10 draws earlier; permutation test by shifting the history."""
import sys; sys.path.insert(0,'src'); from crowdfit import *
f,name=sys.argv[1],sys.argv[2]; d,D,W,u=load(); mu=np.zeros((len(u),3))
for l in open(f):
    r=json.loads(l)
    if (r['name'],r['tau'],r['taub'],r['eps'])==(name,.1,.05,None): mu[r['idx']]=r['mu']
z=[np.log(W[:,k]/mu[:,k]) for k in (0,1)]; al=pd.read_csv('data/draws.csv'); pos={a:i for i,a in enumerate(al.date)}; X=np.zeros((len(al),45))
for k in range(1,7): X[np.arange(len(al)),al[f'n{k}'].values-1]=1
i0=np.array([pos[a] for a in d.date]); R=np.stack([[X[i-l][D[k]].sum() for k,i in enumerate(i0)] for l in range(1,11)],1)
print("lag: slope of log residual per repeated number, tier 3 (t), tier 4 (t)")
for l in range(10):
    o=[]
    for zz in z: b,a=np.polyfit(R[:,l],zz,1); e=zz-a-b*R[:,l]; se=e.std()/R[:,l].std()/np.sqrt(len(zz)-2); o+= [b,b/se]
    print("  %2d  %+.4f (%+.1f)   %+.4f (%+.1f)   n(k) %s"%(l+1,*o,np.bincount(R[:,l].astype(int)).tolist()))
r=R[:,0]; print("mean residual by number of repeats from the previous draw:",[(int(k),int((r==k).sum()),round(z[0][r==k].mean(),4),round(z[1][r==k].mean(),4)) for k in range(4) if (r==k).any()])
obs=np.corrcoef(r,z[0])[0,1]; sh=[np.corrcoef(np.roll(z[0],s),r)[0,1] for s in range(1,len(r))]; print("shift test: |r| >= observed in",sum(abs(np.array(sh))>=abs(obs)),"of",len(sh),"shifts; first half r %.3f, second half r %.3f"%(np.corrcoef(r[:155],z[0][:155])[0,1],np.corrcoef(r[155:],z[0][155:])[0,1]))
