#!/usr/bin/env python3
"""Expected net payout of a set of tickets over all 8,145,060 draws, with own tickets sharing the same pools, averaged over fitted crowd models.
evaluate(T, models, u) -> dict; T: (K,6) 1-based."""
import sys; sys.path.insert(0,'src'); from value import *
from tables import last_numbers
_M=None
def masks():
    global _M
    if _M is None: _M=(1<<alltickets().astype(np.int64)).sum(1).astype(np.uint64)
    return _M
def hitcounts(T):
    M=masks(); H=np.zeros((N6,7),np.int8)
    for t in np.asarray(T): h=np.bitwise_count(M&np.uint64(sum(1<<(int(x)-1) for x in t))); H[np.arange(N6),h]+=1
    return H
def own(pool,al,mu,n,kmax=None):
    """n own winners share pool with K others: expected net for me, n vector over the selected draws"""
    r=np.zeros(len(n))
    for k in np.unique(n):
        if k>0: i=n==k; lo,hi=max(mu[i].min()*.999,1e-9),mu[i].max()*1.001; g=np.exp(np.linspace(np.log(lo),np.log(hi),200)); km=int(hi+12*np.sqrt(hi+al*hi*hi)+30) if kmax is None else kmax; y=pmf(g,al,km)@net(pool/(k+np.arange(km+1))); r[i]=k*np.interp(np.log(np.maximum(mu[i],lo)),np.log(g),y)
    return r
def crowdmodels(f,date):
    d,D,W,uu=load(); L6=last_numbers(date)
    for l in open(f):
        r=json.loads(l); m=Model(D[:2],W[:2],uu[:2],r['groups'],extra=r['extra'],nth=4); x=np.array(r['x']); rng=np.random.default_rng([abs(r['seed']),7]); x[L6]-=max(0,rng.normal(.045,.012)); yield r,m,x,np.exp(rng.normal(0,.05))
def evaluate(sets,f,u,date,jack=JACK,pool51=POOL51,verbose=False,limit=None):
    """sets: dict name -> (K,6); returns dict name -> list of per-model results"""
    H={k:hitcounts(T) for k,T in sets.items()}; R={k:[] for k in sets}
    for j,(r,m,x,fu) in enumerate(crowdmodels(f,date)):
        if limit and j>=limit: break
        uu=u*fu; la=m.split(x)[-1]; a3,a4,a5=np.exp(la); a5=max(a5,1e-3); S=np.exp(m.split(x)[-2])*uu; q,p3,p4,p5=crowd(x,m)
        for k,h in H.items():
            w3,w4,w5,w6=[np.flatnonzero(h[:,z]) for z in (3,4,5,6)]; e={}; tot=np.zeros(N6)
            v=own(7*uu,a3,S*p3[w3],h[w3,3]); tot[w3]+=v; e['3']=v.sum()/N6
            e5=(1+a5*S*p5[w4])**(-1/a5); e5=np.where(h[w4,5]>0,0,e5); v=own(3*uu,a4,S*p4[w4],h[w4,4])*(1-e5)+own(8*uu,a4,S*p4[w4],h[w4,4])*e5; tot[w4]+=v; e['4']=v.sum()/N6
            v=own(5*uu,a5,S*p5[w5]*38/39,h[w5,5]); tot[w5]+=v*38/39; e['5']=v.sum()/N6*38/39; v=own(pool51,a5,S*p5[w5]/39,h[w5,5],40); tot[w5]+=v/39; e['5+1']=v.sum()/N6/39
            v=own(jack,a5,S*q[w6],h[w6,6],40); tot[w6]+=v; e['6']=v.sum()/N6; anyw=(h[:,3:]>0).any(1); lam=S*q[w6]; J=int(jack//100000)
            alone=sum(np.exp(gammaln(i+1/a5)-gammaln(1/a5)-gammaln(i+1)-np.log1p(a5*lam)/a5+i*np.log(np.maximum(a5*lam,1e-300)/(1+a5*lam))) for i in range(max(J,1))) if J>0 else 0*lam
            e.update(net=sum(e[z] for z in ('6','5+1','5','4','3')),p100=float(np.sum(alone)/N6),alone=float(np.mean(alone)),pany=float(anyw.mean()),ntick=float((h[:,3:].sum())/N6)); e['net_given_win']=e['net']/e['pany']; e['net_per_winning_ticket']=e['net']/e['ntick']; e['mean3']=e['3']/(h[:,3].sum()/N6); e['mean4']=e['4']/(h[:,4].sum()/N6); e['mean5']=e['5']/(h[:,5].sum()/N6*38/39); R[k].append(e)
        if verbose: print(j,r['name'],r['seed'],{k:round(v[-1]['net'],4) for k,v in R.items()},flush=True)
    return R
