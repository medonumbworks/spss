#!/usr/bin/env python3
"""Expected net payout of EVERY ticket under a crowd model, exact over all draws.
For each draw D the expected number of other winners per tier comes from the crowd model; payouts are net of tax; V(T) = sum over the draws that T wins.
tables(x, model, u) -> dict of arrays over all 8,145,060 tickets (colex order), in EUR per ticket: v3,v4,v5,v51,v6 and alone = P(no other winner of tier 6 | T wins)."""
import sys; sys.path.insert(0,'src'); from crowdfit import *
def net(g): g=np.asarray(g,float); return g-(.10*np.clip(g-100,0,1400)+.15*np.clip(g-1500,0,2500)+.20*np.clip(g-4000,0,66000)+.30*np.clip(g-70000,0,None))
POOL51=7000.; JACK=150000.; B5,B6=.74,.6      # calibration slopes of tier 5 (results/slope.txt) and of the exact ticket (assumed, no data can measure it)
def pmf(mu,al,kmax):
    """negative binomial pmf for k=0..kmax, mean mu (array), dispersion al"""
    r=1/al; k=np.arange(kmax+1); return np.exp(gammaln(k+r)-gammaln(r)-gammaln(k+1)+r*np.log(r/(r+mu[:,None]))+k*np.log(np.maximum(mu[:,None],1e-300)/(r+mu[:,None])))
def share_net(pool,al,mu,kmax=None):
    """E[net(pool/(1+K))], K others ~ NB(mu,al); tabulated on a fine log grid and interpolated"""
    lo,hi=max(mu.min()*.999,1e-9),mu.max()*1.001; g=np.exp(np.linspace(np.log(lo),np.log(hi),400)); km=int(hi+12*np.sqrt(hi+al*hi*hi)+30) if kmax is None else kmax; k=np.arange(km+1)
    y=pmf(g,al,km)@net(pool/(1+k)); return np.interp(np.log(np.maximum(mu,lo)),np.log(g),y)
def crowd(x,m,nth=4):
    """probabilities: q (each ticket) and expected share of tickets with 3,4,5 hits for each draw"""
    w,E=m.wE(x); _,_,xr,xl,le,lk,la=m.split(x); eps=1/(1+np.exp(-le)); Z,F3,F4,F5,q=forward(w,E,xr,xl,nth,True); q=q.astype(float)
    n5=gather(np.zeros(N3),np.zeros(N4),F5,nth)-6*q; n4=gather(np.zeros(N3),F4,-5*F5,nth)+15*q; n3=gather(F3,-4*F4,10*F5,nth)-20*q
    f=lambda n,p: eps*p+(1-eps)*n/Z; g=lambda x,p,b: x if b==1 else (lambda y: p*y/y.mean())((x/p)**b); return g(f(q,1/N6),1/N6,B6),f(n3,P0[0]),f(n4,P0[1]),g(f(n5,P0[2]),P0[2],B5)
def hit_sums(f,k,nth=4):
    """for every ticket T: sum of f(D) over all draws with exactly k hits"""
    F3,F4,F5=scatter(f,nth); z3,z4=np.zeros(N3),np.zeros(N4)
    return gather(F3,-4*F4,10*F5,nth)-20*f if k==3 else gather(z3,F4,-5*F5,nth)+15*f if k==4 else gather(z3,z4,F5,nth)-6*f
def tables(x,m,u,nth=4,jack=JACK,pool51=POOL51,cr=None):
    la=m.split(x)[-1]; a3,a4,a5=np.exp(la); a5=max(a5,1e-3); S=np.exp(m.split(x)[-2])*u; q,p3,p4,p5=crowd(x,m,nth) if cr is None else cr
    f3=share_net(7*u,a3,S*p3); e5=(1+a5*S*p5)**(-1/a5); f4=share_net(3*u,a4,S*p4)*(1-e5)+share_net(8*u,a4,S*p4)*e5
    f5=share_net(5*u,a5,S*p5*38/39); f51=share_net(pool51,a5,S*p5/39,40)
    v3=hit_sums(f3,3,nth)/N6; v4=hit_sums(f4,4,nth)/N6; v5=hit_sums(f5,5,nth)/N6*38/39; v51=hit_sums(f51,5,nth)/N6/39
    v6=share_net(jack,a5,S*q,40)/N6; alone=(1+a5*S*q)**(-1/a5); return dict(v3=v3,v4=v4,v5=v5,v51=v51,v6=v6,alone=alone)
if __name__=="__main__":       # test against direct enumeration for one ticket
    d,D,W,u=load(); m=Model(D[::6],W[::6],u[::6],['pair'],nth=2); x=m.fit(iters=25); t=time.time(); cr=crowd(x,m,2); R=tables(x,m,1120.,2,cr=cr); print("tables sec %.1f"%(time.time()-t))
    T=np.array([4,15,21,33,34,44]); i=rank(T); A=alltickets(); h=np.isin(A,T).sum(1); q,p3,p4,p5=cr
    print("average over all draws of tier shares / chance",[float(p.mean()/c) for p,c in zip((p3,p4,p5),P0)]); 
    # direct: expected 3-, 4-, 5-hit shares for draw D=T
    print("draw sums",[float(q[h==k].sum()/p[i]) for k,p in ((3,p3),(4,p4),(5,p5))])
    la=m.split(x)[-1]; S=np.exp(m.split(x)[-2])*1120; f=share_net(7*1120.,np.exp(la[0]),S*p3); print("v3 direct/table",float(f[h==3].sum()/N6/R['v3'][i]))
    for k in R: print(k,"mean %.6f sd %.6f min %.6f max %.6f"%(R[k].mean(),R[k].std(),R[k].min(),R[k].max()))
