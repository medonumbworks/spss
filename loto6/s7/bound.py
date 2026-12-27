"""Proven upper bound for TOP with 24 tickets + 1 system, any two sharing at most 3 numbers: every set of 4 numbers lies in at most one entry (Lagrange prices, subgradient). Valid for any prices >= 0."""
import sys,numpy as np,itertools,time; SP='/tmp/claude-0/s/825534497922/scratchpad/l6'; from math import comb
V=np.fromfile(SP+'/TOP.f32',np.float32); nc=150000; idx=np.argpartition(-V,nc)[:nc]; th=float(np.sort(V)[-nc-1]); C=np.array([[comb(n,k) for k in range(8)] for n in range(46)])
def unrank(r):
    T=np.zeros((len(r),6),int); r=r.copy()
    for k in range(6,0,-1): c=C[:,k]; a=np.searchsorted(c,r,'right')-1; T[:,k-1]=a; r=r-c[a]
    return T
qr=lambda A: sum(C[A[:,i],i+1] for i in range(4)); T=unrank(idx); w=V[idx].astype(float); Q=np.stack([qr(T[:,list(s)]) for s in itertools.combinations(range(6),4)],1)
b=np.fromfile(SP+'/sys.bin',np.dtype([('a','u1',7),('v','<f4')])); ths=float(b['v'].min()); A=b['a'].astype(int); wv=b['v'].astype(float); QS=np.stack([qr(A[:,list(s)]) for s in itertools.combinations(range(7),4)],1); print("candidates",len(w),"others <= %.6f"%th,"; systems",len(wv),"others <= %.5f"%ths)
p=np.zeros(comb(45,4)); best=1e9; t=time.time(); LB=float(sys.argv[1])
for it in range(100000):
    if time.time()-t>45: break
    rc=w-p[Q].sum(1); rs=wv-p[QS].sum(1); j=np.argpartition(-rc,24)[:24]; k=int(rs.argmax()); tail=np.maximum(rc[j],th); B=tail.sum()+max(rs[k],ths)+p.sum(); 
    if it==0: print("trivial bound %.5f"%B)
    best=min(best,B); g=np.bincount(Q[j].ravel(),minlength=len(p))+np.bincount(QS[k],minlength=len(p))-1.; g[(p<=0)&(g<0)]=0; n=(g*g).sum(); 
    if n==0: break
    p=np.maximum(0,p+(.9*.997**(it/8))*(B-LB)/n*g)
print("iterations",it,"proven upper bound TOP %.5f"%best)
