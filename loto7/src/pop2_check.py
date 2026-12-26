# exactness check of the DP: brute force over all C(35,7) tickets for one draw with random parameters
import sys; sys.path.insert(0,'src')
from popmodel2 import *
import itertools, time
rng=np.random.default_rng(1); th=rng.normal(0,.2,35); th-=th.mean(); h=np.array([-.4,.1,.05,.0,-.1])
T=np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(35),7)),dtype=np.int8,count=NC*7).reshape(NC,7)
full=np.concatenate([[0],h,np.zeros(40)]); lp=th[T].sum(1)+full[np.diff(T,axis=1)].sum(1); p=np.exp(lp); p/=p.sum()
D=np.array([4,8,25,29,30,32,33]); b=17
k=np.isin(T,D).sum(1); q=(T==b).any(1)
br=[p[(k==6)&q].sum(),p[(k==6)&~q].sum(),p[(k==5)&q].sum(),p[(k==5)&~q].sum(),p[(k==4)&q].sum(),p[(k==4)&~q].sum(),p[(k==3)&q].sum(),p[(k==0)&q].sum()]
dp=np.array(probs(jnp.array(th),gapmat(jnp.array(h)),jnp.array(D[None]),jnp.array([b])))[0]
print("max relative difference DP vs brute force:",np.abs(dp/np.array(br)-1).max())
