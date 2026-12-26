import sys; sys.path.insert(0,'src')
from popmodel2 import *
import time, json
tau=float(sys.argv[1]); tauh=float(sys.argv[2]); G=int(sys.argv[3]); split=sys.argv[4]    # split: last | first | mid
d,D,b,W,S=load(); n=len(d); idx=np.arange(n)
te={"last":idx[200:],"first":idx[:100],"mid":idx[100:200]}[split]; tr=np.setdiff1d(idx,te)
t=time.time(); p,v,_=fit(D[tr],b[tr],W[tr],S[tr],tau,tauh,G)
def ev(ix):
    mu=np.array(mean_counts(p,jnp.array(D[ix]),jnp.array(b[ix]),jnp.array(S[ix]))); mu0=S[ix][:,None]*np.array(P0v); w=W[ix]
    al=np.exp(np.array(p["la"])); ll=np.array(nb_ll(jnp.array(w),jnp.array(mu),jnp.array(al)[None,:])).sum(0)
    return mu,mu0,w,ll
out={"tau":tau,"tauh":tauh,"G":G,"split":split,"loss":round(v,2),"eps":round(float(jax.nn.sigmoid(p["leps"])),3),"g":np.round(np.exp(np.array(p["h"])),3).tolist(),"sec":round(time.time()-t,1)}
for nm,ix in (("train",tr),("test",te)):
    mu,mu0,w,ll=ev(ix); out[nm+"_nbll"]=round(float(ll.sum()),1)
    out[nm+"_sd"]={k:round(float(np.std(np.log((w[:,j]+.5)/(mu[:,j]+.5)))),3) for j,k in enumerate(TIERS) if k!="6+1"}
    if nm=="test": out["uniform_sd"]={k:round(float(np.std(np.log((w[:,j]+.5)/(mu0[:,j]+.5)))),3) for j,k in enumerate(TIERS) if k!="6+1"}
print(json.dumps(out))
