#!/usr/bin/env python3
"""Maximum-weight packing of 30 tickets (no two share more than 2 numbers = no triple of numbers used twice).
(1) LP relaxation over ALL 6,724,520 tickets by column generation: every pricing step looks at every ticket, so
    bound = 30 z + sum(y) + 30*max(0, largest reduced cost) is a proven upper limit for any such set;
(2) integer programme on the generated columns (HiGHS); (3) simulated annealing and (4) randomised greedy over all tickets, for comparison.
usage: lp_pack.py weights.f32 out.json seed   (weights: float32[C(35,7)] in colex order)"""
import sys, json, time, ctypes, numpy as np, itertools
from math import comb
import highspy, scipy.sparse as sp
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
LIB=ctypes.CDLL(sys.argv[4] if len(sys.argv)>4 else '/tmp/claude-0/s/825534497922/scratchpad/libpack.so'); NC=comb(35,7)
LIB.price.restype=ctypes.c_int64; LIB.price.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
LIB.anneal.restype=ctypes.c_double; LIB.anneal.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_int64,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
LIB.greedy.restype=ctypes.c_double; LIB.greedy.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_double,ctypes.c_uint64,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
w=np.fromfile(sys.argv[1],dtype=np.float32).copy(); scale=float(np.sort(w)[-1]); w/=scale; N=30
def unrank(r):
    t=[]; 
    for k in range(7,0,-1):
        x=k-1
        while comb(x+1,k)<=r: x+=1
        t.append(x); r-=comb(x,k)
    return tuple(sorted(t))
tri=lambda t:[comb(a,1)+comb(b,2)+comb(c,3) for a,b,c in itertools.combinations(t,3)]
def rank(t): return sum(comb(x,i+1) for i,x in enumerate(sorted(t)))
t0=time.time(); log=[]
top30=float(np.sort(w)[-30:].sum())
# starting columns: annealing solution + best tickets
buf=np.zeros(64,dtype=np.uint64); sd=int(sys.argv[3])
sa=LIB.anneal(w.ctypes.data,sd,8_000_000,0.02,0.0002,N,2,8,buf.ctypes.data); S_sa=[tuple(i for i in range(35) if int(m)>>i&1) for m in buf[:N]]; t1=time.time()
cand=np.argsort(-w)[:300000].astype(np.int64).copy(); gr=LIB.greedy(w.ctypes.data,cand.ctypes.data,len(cand),0.02,sd,N,2,200,buf.ctypes.data); S_gr=[tuple(i for i in range(35) if int(m)>>i&1) for m in buf[:N]]; t2=time.time()
print(f"top-30 sum {top30:.5f}  annealing {sa:.5f} ({t1-t0:.0f}s)  greedy {gr:.5f} ({t2-t1:.0f}s)",flush=True)
cols=dict.fromkeys([rank(t) for t in S_sa+S_gr]+[int(x) for x in cand[:1500]]); cols=list(cols); inlp=set(cols)
rk=np.zeros(4000,dtype=np.int64); rv=np.zeros(4000); mx=ctypes.c_double(); best_ub=1e9
h=highspy.Highs(); h.setOptionValue("output_flag",False); h.setOptionValue("threads",4)
for i in range(6545): h.addRow(-highspy.kHighsInf,1.0,0,[],[])
h.addRow(float(N),float(N),0,[],[]); h.changeObjectiveSense(highspy.ObjSense.kMaximize)
def add(cs):
    for r in cs: q=sorted(tri(unrank(r)))+[6545]; h.addCol(float(w[r]),0.0,highspy.kHighsInf,36,np.array(q,dtype=np.int32),np.ones(36))
add(cols)
for it in range(60):
    h.run(); sol=h.getSolution(); obj=h.getInfo().objective_function_value; du=np.array(sol.row_dual); y=np.maximum(du[:6545],0).copy(); z=float(du[6545])
    n=LIB.price(w.ctypes.data,y.ctypes.data,z,1e-7,1500,rk.ctypes.data,rv.ctypes.data,ctypes.byref(mx)); ub=30*z+y.sum()+30*max(0,mx.value); best_ub=min(best_ub,ub)
    new=[int(r) for r in rk[:n] if int(r) not in inlp]
    print(f"it {it} columns {len(cols)} LP {obj:.6f} max reduced cost {mx.value:.2e} upper bound {best_ub:.6f} new {len(new)} time {time.time()-t0:.0f}s",flush=True)
    if not new or best_ub-obj<2e-5: break
    if time.time()-t0>float(sys.argv[5] if len(sys.argv)>5 else 600): break
    add(new); cols+=new; inlp|=set(new)
json.dump(dict(scale=scale,top30=top30,annealing=sa,greedy=gr,lp=obj,upper_bound=best_ub,columns=len(cols),seconds=time.time()-t0,set_annealing=[[x+1 for x in t] for t in S_sa],set_greedy=[[x+1 for x in t] for t in S_gr],pool=cols),open(sys.argv[2],'w'))
