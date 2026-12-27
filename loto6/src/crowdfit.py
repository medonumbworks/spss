#!/usr/bin/env python3
"""Crowd model for Loto 6/45: P(T) = eps/C(45,6) + (1-eps) q(T)/Z,  log q = sum theta_i + sum over pairs B_ij + run3 + low31.
B_ij = distance effect beta_|i-j| + optional slip-grid effects (row, column, vertical/diagonal neighbours for width w).
Counts per tier (3, 4, 5 incl. 5+1) ~ negative binomial with mean kappa*u*P(tier). All sums run over all 8,145,060 tickets.
Penalties: theta ~ N(0,tau), pair effects ~ N(0,taub)."""
import sys,json,time; sys.path.insert(0,'src')
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, digamma
from crowdlib import *
P0=np.array([182780,11115,234])/N6
def load(path='data/winners.csv',last=None):
    d=pd.read_csv(path).sort_values('date'); d=d[d.w3>0].reset_index(drop=True)      # 24 Mar 2024 is published without winners
    P={k:d['w'+k]*d['p'+k] for k in ('5','4','3')}
    # one unit u = 1/7 of pool 3 = 1/3 of pool 4 = 1/5 of pool 5; weighted by the rounding error (payouts are rounded to a cent per winner); an empty tier 5 falls to tier 4
    num=den=0.
    for k,sh in (('5',5.),('4',np.where(d.w5>0,3.,8.)),('3',7.)):
        w=d['w'+k].values.astype(float); v=np.where(w>0,(sh/np.maximum(w,1)/.0029)**2,0); num=num+v*(P[k]/sh).values; den=den+v
    d['u']=num/den
    D=d[[f'n{i}' for i in range(1,7)]].values-1; W=np.stack([d.w3,d.w4,d.w5+d['w5+1']],1).astype(float); return d,D,W,d.u.values
def grid_features(groups):
    """list of (name, 45x45 0/1 matrix) of pair effects"""
    i,j=np.meshgrid(np.arange(45),np.arange(45),indexing='ij'); d=abs(i-j); out=[]
    if 'pair' in groups:
        for g in range(1,30): out.append((f'd{g}',(d==g)))
    if 'gapn' in groups:
        for g in range(1,6): out.append((f'd{g}',(d==g)))
    if 'dec' in groups: out.append(('decade',((i+1)//10==(j+1)//10)&(d>0)))
    if 'last' in groups: out.append(('lastdigit',((i+1)%10==(j+1)%10)&(d>0)))
    if 'par' in groups: out.append(('parity',(i%2==j%2)&(d>0)))
    for w in range(5,16):
        r,s=i//w,j//w; c,e=i%w,j%w
        if f'row{w}' in groups: out.append((f'row{w}',(r==s)&(d>0)))
        if f'col{w}' in groups: out.append((f'col{w}',(c==e)&(d>0)))
        if f'nb{w}' in groups: out+= [(f'h{w}',(d==1)&(r==s)),(f'v{w}',d==w),(f'dg{w}',(abs(r-s)==1)&(abs(c-e)==1))]
    return [(n,m.astype(float)) for n,m in out]
class Model:
    def __init__(s,D,W,u,groups,tau=.1,taub=.05,extra=('run3',),nth=1):
        s.D,s.W,s.u,s.tau,s.taub,s.nth=D,W,u,tau,taub,nth; s.f=grid_features(groups); s.M=np.array([m for _,m in s.f]).reshape(-1,45,45); s.names=[n for n,_ in s.f]; s.nb=len(s.f); s.extra=extra
        s.i3,s.i4,s.i5,s.i6=rank(subsets(D,3)),rank(subsets(D,4)),rank(subsets(D,5)),rank(D)
        s.np=45+s.nb+2+2+3        # theta, beta, run3, low31, logit eps, log kappa, log alpha(3)
    def split(s,x): k=45+s.nb; return x[:45],x[45:k],x[k],x[k+1],x[k+2],x[k+3],x[k+4:k+7]
    def start(s): x=np.zeros(s.np); k=45+s.nb; x[k+2]=-1.; x[k+3]=np.log(177.8); x[k+4:]=[-5,-5,-4]; return x
    def wE(s,x): th,be,*_=s.split(x); return np.exp(th-th.mean()),np.exp(np.tensordot(be,s.M,1)) if s.nb else np.ones((45,45))
    def tier(s,x,D=None):
        """normalised crowd probabilities of 3, 4, 5 hits (uniform part excluded)"""
        w,E=s.wE(x); _,_,xr,xl,*_=s.split(x); Z,F3,F4,F5=forward(w,E,xr,xl,s.nth); s.c=(w,E,xr,xl,Z)
        i3,i4,i5,Dd=(s.i3,s.i4,s.i5,s.D) if D is None else (rank(subsets(D,3)),rank(subsets(D,4)),rank(subsets(D,5)),D)
        lq=np.log(w)[Dd].sum(1); lE=np.log(E); 
        for a in range(6):
            for b in range(a+1,6): lq=lq+lE[Dd[:,a],Dd[:,b]]
        s.runD=((Dd[:,2:]-Dd[:,:-2])==2).sum(1); s.lowD=Dd[:,5]<31; q=np.exp(lq+xr*s.runD+xl*s.lowD); s.q=q
        a3,a4,a5=F3[i3].sum(1),F4[i4].sum(1),F5[i5].sum(1); n5=a5-6*q; n4=a4-5*a5+15*q; n3=a3-4*a4+10*a5-20*q; return np.stack([n3,n4,n5],1)/Z
    def mu(s,x,D=None,u=None):
        N=s.tier(x,D); *_,le,lk,la=s.split(x); eps=1/(1+np.exp(-le)); return np.exp(lk)*(s.u if u is None else u)[:,None]*(eps*P0+(1-eps)*N),N,eps
    def loss(s,x):
        mu,N,eps=s.mu(x); th,be,xr,xl,le,lk,la=s.split(x); r=np.exp(-la); W=s.W; k=np.exp(lk)*s.u[:,None]
        ll=(gammaln(W+r)-gammaln(r)-gammaln(W+1)+r*np.log(r/(r+mu))+W*np.log(mu/(r+mu))).sum()
        dmu=W/mu-(W+r)/(r+mu); dr=(digamma(W+r)-digamma(r)+np.log(r/(r+mu))+1-(r+W)/(r+mu)).sum(0)
        w,E,xr_,xl_,Z=s.c; R=dmu*k*(1-eps)/Z; r3,r4,r5=R.T                     # d ll / d N_k*Z
        G3,G4,G5=np.zeros(N3),np.zeros(N4),np.zeros(N5); np.add.at(G3,s.i3,r3[:,None]); np.add.at(G4,s.i4,(r4-4*r3)[:,None]); np.add.at(G5,s.i5,(r5-5*r4+10*r3)[:,None])
        gt,gB,gr,gl,_=backward(w,E,G3,G4,G5,-(R*N).sum(),xr_,xl_,s.nth); sp=(-20*r3+15*r4-6*r5)*s.q
        np.add.at(gt,s.D,sp[:,None])
        for a in range(6):
            for b in range(a+1,6): np.add.at(gB,(s.D[:,a],s.D[:,b]),sp)
        gr+=(sp*s.runD).sum(); gl+=(sp*s.lowD).sum(); g=np.zeros(s.np); g[:45]=gt-gt.mean(); K=45+s.nb
        if s.nb: g[45:K]=np.tensordot(s.M,gB,([1,2],[0,1]))
        g[K]=gr if 'run3' in s.extra else 0; g[K+1]=gl if 'low31' in s.extra else 0; g[K+2]=(dmu*k*(P0-N)).sum()*eps*(1-eps); g[K+3]=(dmu*mu).sum(); g[K+4:]=-dr*r
        pen=.5*(th**2).sum()/s.tau**2+.5*(be**2).sum()/s.taub**2+.5*(xr**2)/.1**2+.5*xl**2/.1**2+.5*(le+1)**2/4+.5*((la+5)**2).sum()/9
        gp=np.concatenate([th/s.tau**2,be/s.taub**2,[xr/.01,xl/.01,(le+1)/4,0],(la+5)/9]); return -ll+pen,-g+gp
    def fit(s,x0=None,iters=200,eps=None):
        x0=s.start() if x0 is None else x0.copy(); K=45+s.nb; bd=[(None,None)]*s.np; bd[K+2]=(-5,3) if eps is None else (np.log(eps/(1-eps)),)*2; 
        if eps is not None: x0[K+2]=np.log(eps/(1-eps))
        if 'run3' not in s.extra: bd[K]=(0,0)
        if 'low31' not in s.extra: bd[K+1]=(0,0)
        r=minimize(s.loss,x0,jac=True,method='L-BFGS-B',bounds=bd,options=dict(maxiter=iters,maxfun=iters*2,ftol=1e-9,gtol=1e-2)); s.x=r.x; s.val=r.fun; s.nit=r.nit; return r.x
def nbll(W,mu,la): r=np.exp(-la); return gammaln(W+r)-gammaln(r)-gammaln(W+1)+r*np.log(r/(r+mu))+W*np.log(mu/(r+mu))
if __name__=="__main__":         # gradient test
    d,D,W,u=load(); m=Model(D[:60],W[:60],u[:60],['pair','row9','nb9'],extra=('run3','low31'),nth=4); rng=np.random.default_rng(0); x=m.start(); x[:m.np-7]+=rng.normal(0,.05,m.np-7); x[45+m.nb]=.05; x[46+m.nb]=-.03
    f,g=m.loss(x); mx=0
    for k in list(rng.integers(0,45,4))+list(range(45,m.np,9))+list(range(m.np-7,m.np)):
        y=x.copy(); y[k]+=1e-5; z=x.copy(); z[k]-=1e-5; n=(m.loss(y)[0]-m.loss(z)[0])/2e-5; mx=max(mx,abs(n-g[k])/(1+abs(n)))
    print("largest relative gradient error",mx)
