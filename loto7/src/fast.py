#!/usr/bin/env python3
"""Fast annealing with the pair stand-in, then exact any-prize counts. usage: fast.py SP K1 K3 iters runs seed outprefix [b2] [T0 T1] [start.txt]   (K in million outcomes per unit)"""
import sys, ctypes, json, subprocess, time, itertools, numpy as np
from math import comb
SP,K1,K3,it,runs,seed,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(float(sys.argv[4])),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; b2=float(sys.argv[8]) if len(sys.argv)>8 else 0.387; T0,T1=(float(sys.argv[9]),float(sys.argv[10])) if len(sys.argv)>10 else (0.5,0.01)
L=ctypes.CDLL(f'{SP}/libpack.so'); L.anneal2.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint64,ctypes.c_int64,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]; L.anneal2.restype=None
w1=np.fromfile(f'{SP}/T_w1x.f32',dtype=np.float32); w3=np.fromfile(f'{SP}/T_w3x.f32',dtype=np.float32); w=(K1*w1+K3*w3); w[w3<-900]=-1000; w=w.astype(np.float32)
q=np.array([725312,883256,1251426,3e9,3e9,3e9,3e9,3e9])*b2/1e6; S=np.zeros(runs*30,np.uint64); v=np.zeros(runs); t=time.time()
st=np.array([sum(1<<(int(x)-1) for x in l.split()[1:8]) for l in open(sys.argv[11]) if l.strip()],dtype=np.uint64) if len(sys.argv)>11 else None
L.anneal2(w.ctypes.data,q.ctypes.data,seed,it,T0,T1,30,2,runs,st.ctypes.data if st is not None else None,S.ctypes.data,v.ctypes.data); S=S.reshape(runs,30); t=time.time()-t
rk=lambda m: sum(comb(x,k+1) for k,x in enumerate([i for i in range(35) if int(m)>>i&1])); R=[]
for r in range(runs):
    f=f"{out}_{r}.txt"; open(f,'w').write("\n".join(f"{k+1} "+" ".join(str(i+1) for i in range(35) if int(m)>>i&1) for k,m in enumerate(S[r]))+"\n"); e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout); a=sum(float(w1[rk(m)]) for m in S[r]); b=sum(float(w3[rk(m)]) for m in S[r]); R.append((e['any']/1e6+K1*a+K3*b,e['p_any'] if 'p_any' in e else e['any']/e['outcomes'],a,b,f))
R.sort(reverse=True); print(f"K1 {K1} K3 {K3} iters {it:.0e} runs {runs} seed {seed}: {t:.0f}s")
for x in R[:6]: print(f"   F {x[0]:.4f}M any {x[1]:.5f} w1 {x[2]:.4f} w3 {x[3]:.4f} {x[4]}")
