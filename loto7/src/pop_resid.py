import sys; sys.path.insert(0,'src')
from popmodel import *
d,D,b,W,S=load(); n=len(d)
p,v,_=fit(D,b,W,S,0.1)
mu=np.array(mean_counts(p,jnp.array(D),jnp.array(b),jnp.array(S)))
R=np.log((W+0.5)/(mu+0.5)); z=(W-mu)/np.sqrt(mu)
df=pd.DataFrame(R,columns=TIERS); df['date']=d.date; df['S']=S
bad=df[(df['4'].abs()>0.25)|(df['0+1'].abs()>0.2)|(df['3+1'].abs()>0.25)]
D1=D+1
print(pd.concat([bad.round(2),pd.Series([" ".join(map(str,D1[i]))+" + "+str(b[i]+1) for i in bad.index],index=bad.index)],axis=1).to_string())
# features of the draw
F={}
F['adj pairs']=(np.diff(D1,axis=1)==1).sum(1)
F['sum']=D1.sum(1); F['range']=D1[:,-1]-D1[:,0]; F['odd']=(D1%2==1).sum(1)
F['sd gaps']=np.diff(D1,axis=1).std(1)
for m in (5,7,10): 
    col=(D1-1)%m; row=(D1-1)//m
    F[f'max same col w={m}']=np.array([np.bincount(c).max() for c in col]); F[f'max same row w={m}']=np.array([np.bincount(c).max() for c in row])
F['n<=12']=(D1<=12).sum(1); F['n>31']=(D1>31).sum(1)
F['dow Sat']=(pd.to_datetime(d.date).dt.dayofweek==5).astype(int).values; F['t']=np.arange(n)/n
F['last-draw overlap']=np.array([0]+[len(set(D[i])&set(D[i-1])) for i in range(1,n)])
ok=~df.index.isin(bad.index)
print("correlation of residual log(W/mu) with draw features (clean draws, n=%d; |r|>%.2f is 3 sigma)"%(ok.sum(),3/np.sqrt(ok.sum())))
for k,x in F.items():
    print(f"{k:22s}"+" ".join(f"{t}:{np.corrcoef(x[ok],R[ok,j])[0,1]:+.2f}" for j,t in enumerate(TIERS) if t not in('6+1',)))
print("sd of residual, clean draws:"," ".join(f"{t}:{R[ok,j].std():.3f}" for j,t in enumerate(TIERS)), " Poisson only:"," ".join(f"{t}:{(1/np.sqrt(mu[ok,j])).mean():.3f}" for j,t in enumerate(TIERS)))
