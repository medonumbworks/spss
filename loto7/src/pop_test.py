import sys; sys.path.insert(0,'src')
from popmodel import *
import time
d,D,b,W,S=load(); n=len(d); print("draws with sales",n,d.date.iloc[0],d.date.iloc[-1])
def report(name,p,idx):
    mu=np.array(mean_counts(p,jnp.array(D[idx]),jnp.array(b[idx]),jnp.array(S[idx]))); w=W[idx]
    mu0=S[idx][:,None]*np.array(P0v)
    dev=lambda m: 2*np.where(w>0,w*np.log(np.where(w>0,w,1)/m),0)-2*(w-m)
    d1=dev(mu).sum(0); d0=dev(mu0).sum(0)
    print(name,"Poisson deviance per draw, model vs uniform:"," ".join(f"{t}:{a/len(idx):.2f}/{c/len(idx):.2f}" for t,a,c in zip(TIERS,d1,d0)))
    cv=[np.std(w[:,j]/mu[:,j]-1) for j in range(len(TIERS))]; cv0=[np.std(w[:,j]/mu0[:,j]-1) for j in range(len(TIERS))]
    print("   relative error of predicted winners (sd): "," ".join(f"{t}:{a:.3f}/{c:.3f}" for t,a,c in zip(TIERS,cv,cv0)))
half=n*2//3; tr=np.arange(half); te=np.arange(half,n)
for tau in (0.03,0.1,0.3):
    t=time.time(); p,v,_=fit(D[tr],b[tr],W[tr],S[tr],tau); print(f"tau={tau} loss={v:.1f} eps={float(jax.nn.sigmoid(p['leps'])):.3f} time={time.time()-t:.1f}s")
    report(" train",p,tr); report(" TEST ",p,te)
w=np.exp(np.array(p['theta']-p['theta'].mean())); print("weights",dict(zip(range(1,36),np.round(w,3))))
print("overdispersion alpha",np.round(np.exp(np.array(p['la'])),6))
