#!/usr/bin/env python3
"""Upper bound for the best 20 tickets with at most one common number per pair (linear packing), by column generation over all tickets.
maximise sum V_t x_t - lam * sum_v phi(r_v),  each pair of numbers used at most once, sum x = K, r_v = number of tickets that contain v,
phi(r) = r(r-1)/2 (convex, piecewise linear): the number of ticket pairs that share a number. Lagrangian bound = LP value + K*max(0,best reduced cost)."""
import sys,ctypes,time; sys.path.insert(0,'src'); from crowdlib import *; import highspy
LP=ctypes.CDLL(SP+'/libprice.so'); LP.list_ge.restype=ctypes.c_long; fp=ctypes.POINTER(ctypes.c_float); ip=ctypes.POINTER(ctypes.c_int)
def list_ge(V,Pm,M,thr,cap=400000,nth=4):
    idx=np.zeros(cap,np.int32); sc=np.zeros(cap,np.float32); b=D()
    n=LP.list_ge(V.ctypes.data_as(fp),P(Pm),P(M),D(thr),idx.ctypes.data_as(ip),sc.ctypes.data_as(fp),ctypes.c_long(cap),ctypes.byref(b),nth); k=min(n,cap); return n,b.value,idx[:k],sc[:k]
PI=np.zeros((45,45),int); PI[np.triu_indices(45,1)]=np.arange(990); PI=PI+PI.T; prs=[(a,b) for a in range(6) for b in range(a+1,6)]
def solve(V,K=20,lam=0.,verbose=True,maxit=200,tol=1e-6,nth=4,start=None,scale=None):
    """V float32 over all tickets (excluded = -1e9). Returns dict(bound, lp, duals, columns, x)."""
    A=alltickets(); scale=scale or 1/np.abs(V[V>-1e8]).max(); Vs=(V*scale).astype(np.float32); Vs[V<=-1e8]=-1e9; ls=lam*scale
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); inf=highspy.kHighsInf
    # rows: 990 pairs <=1; 45 number balance r_v - sum x = 0 ; 1 cardinality
    for _ in range(990): h.addRow(-inf,1.,0,np.array([],np.int32),np.array([]))
    for _ in range(45): h.addRow(0.,0.,0,np.array([],np.int32),np.array([]))
    h.addRow(float(K),float(K),0,np.array([],np.int32),np.array([])); h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    ncol=0
    for v in range(45):
        for s in range(9): h.addCol(-ls*s,0.,1.,1,np.array([990+v],np.int32),np.array([1.])); ncol+=1      # s-th use of number v costs s pairs
    base=ncol; h.addCol(-10.,0.,float(K),1,np.array([1035],np.int32),np.array([1.])); ncol+=1; cols=[]; have=set()
    def add(ix):
        for i in ix:
            if int(i) in have: continue
            have.add(int(i)); t=A[i].astype(int); r=np.concatenate([[PI[t[a],t[b]] for a,b in prs],990+t,[1035]]).astype(np.int32); h.addCol(float(Vs[i]),0.,1.,22,r,np.concatenate([np.ones(15),-np.ones(6),[1.]])); cols.append(int(i))
    n,b,ix,sc=list_ge(Vs,np.zeros((45,45)),np.zeros(45),np.partition(Vs[::50],-600)[-600],nth=nth); add(ix[np.argsort(-sc)[:3000]] if start is None else np.r_[start,ix[np.argsort(-sc)[:1500]]]); best=np.inf; t0=time.time()
    for it in range(maxit):
        h.run(); s=h.getSolution(); obj=h.getInfo().objective_function_value; y=np.array(s.row_dual); Pm=np.zeros((45,45)); iu=np.triu_indices(45,1); Pm[iu]=y[:990]; Pm=Pm+Pm.T; M=-y[990:1035]; sig=y[1035]
        thr=max(tol,0) ; n,b,ix,sc=list_ge(Vs,Pm,M,sig+thr,nth=nth); rc=b-sig; bound=obj+K*max(0,rc); best=min(best,bound)
        if verbose and (it%10==0 or n==0): print(f"  it {it} columns {len(cols)} LP {obj/scale:.6f} bound {best/scale:.6f} new {n} sec {time.time()-t0:.0f}",flush=True)
        if n==0 or best-obj<1e-7: break
        add(ix[np.argsort(-sc)[:1500]])
    x=np.array(s.col_value)[base+1:]; return dict(lp=obj/scale,bound=best/scale,Pm=Pm/scale,M=M/scale,sig=sig/scale,cols=np.array(cols),x=x)
