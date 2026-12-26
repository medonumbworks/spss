#!/usr/bin/env python3
"""Tighter proven bound: LP over all allowed tickets with triple constraints plus clique cuts
   (any two tickets with >=4 numbers in a common 5-set, or >=5 numbers in a common 7-set, share >=3 numbers, so at most one of them can be in the set).
Column generation prices every ticket; the bound 30 z + sum(duals) + 30*max(0, best reduced cost) is valid at every step.
usage: lp_cuts.py weights.f32 previous_lp.json out.json seconds lib"""
import sys, json, time, ctypes, itertools, numpy as np, highspy
from math import comb
L=ctypes.CDLL(sys.argv[5]); NC=comb(35,7); vp=ctypes.c_void_p
L.price2.restype=ctypes.c_int64; L.price2.argtypes=[vp,vp,ctypes.c_double,vp,vp,vp,ctypes.c_int,ctypes.c_double,ctypes.c_int,vp,vp,vp]; L.loads.argtypes=[vp,vp,ctypes.c_int,vp,vp]; L.loads.restype=None
w=np.fromfile(sys.argv[1],dtype=np.float32).copy(); sc=float(w.max()); w/=sc; w[w<-1]=-1000; J=json.load(open(sys.argv[2])); cols=list(J['pool']); lim=float(sys.argv[4]); t0=time.time(); NT=float(__import__('os').environ.get('NT','30'))
def unrank(r,k=7):
    t=[]
    for k in range(k,0,-1):
        x=k-1
        while comb(x+1,k)<=r: x+=1
        t.append(x); r-=comb(x,k)
    return tuple(sorted(t))
mask=lambda t: sum(1<<x for x in t)
h=highspy.Highs(); h.setOptionValue("output_flag",False); h.setOptionValue("threads",int(__import__('os').environ.get('OMP_NUM_THREADS','2')))
for i in range(6545): h.addRow(-highspy.kHighsInf,1.0,0,[],[])
h.addRow(NT,NT,0,[],[]); h.changeObjectiveSense(highspy.ObjSense.kMaximize)
CF=np.zeros(20000,np.uint64); CN=np.zeros(20000,np.int32); nf=0; CM=[]; inlp=set(); allc=[]
def addcols(cs):
    for r in cs:
        if r in inlp: continue
        t=unrank(r); m=mask(t); q=[comb(a,1)+comb(b,2)+comb(c,3) for a,b,c in itertools.combinations(t,3)]+[6545]
        if nf: q+=[6546+int(f) for f in np.nonzero(np.bitwise_count(CF[:nf]&np.uint64(m))>=CN[:nf])[0]]
        q=np.array(sorted(q),dtype=np.int32); h.addCol(float(w[r]),0.0,highspy.kHighsInf,len(q),q,np.ones(len(q))); inlp.add(r); allc.append(r); CM.append(m)
def addcut(F,need):
    global nf
    CF[nf]=F; CN[nf]=need; ix=np.nonzero(np.bitwise_count(np.array(CM,dtype=np.uint64)&np.uint64(F))>=need)[0].astype(np.int32); h.addRow(-highspy.kHighsInf,1.0,len(ix),ix,np.ones(len(ix))); nf+=1
addcols([r for r in cols if w[r]>-1]); rk=np.zeros(3000,np.int64); rv=np.zeros(3000); mx=ctypes.c_double(); best=1e9; L5=np.zeros(comb(35,5)); L7=np.zeros(NC); hist=[]
rnd=0
while time.time()-t0<lim:
    while True:       # column generation to optimality
        h.run(); s=h.getSolution(); obj=h.getInfo().objective_function_value; du=np.array(s.row_dual); y=np.maximum(du[:6545],0).copy(); z=float(du[6545]); v=np.maximum(du[6546:6546+nf],0).copy() if nf else np.zeros(1)
        act=np.nonzero(v>1e-12)[0]; F_=CF[act].copy(); N_=CN[act].copy(); V_=v[act].copy() if len(act) else np.zeros(1); n=L.price2(w.ctypes.data,y.ctypes.data,z,F_.ctypes.data,N_.ctypes.data,V_.ctypes.data,len(act),1e-7,800,rk.ctypes.data,rv.ctypes.data,ctypes.byref(mx))
        ub=NT*z+y.sum()+(v.sum() if nf else 0)+NT*max(0,mx.value); best=min(best,ub); new=[int(r) for r in rk[:n] if int(r) not in inlp]
        if not new or ub-obj<1e-4 or time.time()-t0>lim: break
        addcols(new)
    print(f"round {rnd} cuts {nf} columns {len(allc)} LP {obj*sc:.5f} proven bound {best*sc:.5f} {time.time()-t0:.0f}s",flush=True); hist.append((nf,obj*sc,best*sc)); rnd+=1
    x=np.array(s.col_value); ix=np.nonzero(x>1e-7)[0]; S=np.array([CM[i] for i in ix],dtype=np.uint64); X=x[ix].copy(); L.loads(S.ctypes.data,X.ctypes.data,len(S),L5.ctypes.data,L7.ctypes.data); k=0
    o=np.argsort(-L5)[:150]; o7=np.argsort(-L7)[:150]
    for r in o:
        if L5[r]>1.01: addcut(mask(unrank(int(r),5)),4); k+=1
    for r in o7:
        if L7[r]>1.01: addcut(mask(unrank(int(r),7)),5); k+=1
    if k==0: break
json.dump(dict(scale=sc,bound=best*sc,history=hist,columns=len(allc),cuts=nf,seconds=time.time()-t0,pool=allc),open(sys.argv[3],'w')); print("final proven bound",best*sc)
