#!/usr/bin/env python3
"""Number of losing slips per draw, and test 'Druga sansa picks a slip' (H1) against 'picks a combination' (H2).
Data: combinations on the slip of (a) 23 known Druga sansa 100,000 EUR winners, (b) 19 known 7 and 6+1 winners.
f(n) = share of slips with n combinations. (a) under H1 ~ f(n) s(n), under H2 ~ n f(n) s(n); (b) ~ n f(n).  s(n)=P(slip wins nothing)=(1-q)^n.
Prior: f ~ Dirichlet(a0 * power law) over size classes.  2000 parallel Metropolis chains, model indicator sampled jointly (product space)."""
import numpy as np, json, sys
rng=np.random.default_rng(11); q=521180/6724520; S=154000
DS=[1]*11+[2]*7+[3]+[4]+[8]+[10]*2; JP=[4,1,10,6,1,2,10,2,8,5,2,2,792,4,5,2,1,1,6]
sizes=np.array([1,2,3,4,5,6,7,8,9,10,12,16,24,50,150,800]); s=(1-q)**sizes; K=len(sizes)
cl=lambda n:int(np.argmin(np.abs(np.log(sizes/n)))); a=np.bincount([cl(n) for n in DS],minlength=K); b=np.bincount([cl(n) for n in JP],minlength=K)
def run(a0,power,C=2000,T=4000,use=(1,1)):
    base=sizes**(-float(power)); base/=base.sum(); al=a0*base
    x=np.log(rng.gamma(al+0.5,size=(C,K))+1e-6)                       # gamma representation of the Dirichlet: f = e^x / sum
    def parts(x):
        g=np.exp(x-x.max(1,keepdims=True)); f=g/g.sum(1,keepdims=True); nf=f*sizes; A=nf.sum(1); B=(f*s).sum(1); D=(nf*s).sum(1); lf=np.log(np.maximum(f,1e-300))
        pr=(al*x-np.exp(x)).sum(1); lb=(b*(lf+np.log(sizes))).sum(1)-b.sum()*np.log(A)
        l1=(a*(lf+np.log(s))).sum(1)-a.sum()*np.log(B); l2=(a*(lf+np.log(s)+np.log(sizes))).sum(1)-a.sum()*np.log(D)
        return pr+use[1]*lb,use[0]*l1,use[0]*l2,S*B/A,S/A
    m=rng.integers(1,3,C); P=parts(x); cur=P[0]+np.where(m==1,P[1],P[2]); keep=[]; ms=[]; tt=[]
    for t in range(T):
        i=rng.integers(0,K,C); st=np.where(rng.random(C)<.5,.5,2.5); y=x.copy(); y[np.arange(C),i]+=st*rng.normal(size=C)
        if t%5==0: y=x+0.15*rng.normal(size=x.shape)
        Q=parts(y); new=Q[0]+np.where(m==1,Q[1],Q[2]); ok=np.log(rng.random(C))<new-cur
        x[ok]=y[ok]; P=tuple(np.where(ok,q_,p_) for q_,p_ in zip(Q,P)); 
        pr1=1/(1+np.exp(np.clip(P[2]-P[1],-700,700))); m=np.where(rng.random(C)<pr1,1,2); cur=P[0]+np.where(m==1,P[1],P[2])
        if t>T//2 and t%10==0: keep.append(P[3][m==1]); ms.append(pr1.mean()); tt.append(P[4][m==1])
    L=np.concatenate(keep); N=np.concatenate(tt); p1=np.mean(ms); half=len(ms)//2
    return dict(a0=a0,power=power,data={"DS":bool(use[0]),"JP":bool(use[1])},P_slip_given_equal_prior=round(p1,4),bayes_factor=round(p1/(1-p1),1),halves=[round(np.mean(ms[:half]),4),round(np.mean(ms[half:]),4)],
        losing_slips={k:int(v) for k,v in zip(("q05","q25","q50","q75","q95"),np.quantile(L,[.05,.25,.5,.75,.95]))},mean_of_inverse=int(1/np.mean(1/L)),all_slips_median=int(np.median(N)),comb_per_slip=round(S/np.median(N),2))
if __name__=="__main__":
    a0,p=float(sys.argv[1]),float(sys.argv[2]); print(json.dumps(run(a0,p)))
    if len(sys.argv)>3: print(json.dumps(run(a0,p,use=(1,0)))); print(json.dumps(run(a0,p,use=(0,1))))
