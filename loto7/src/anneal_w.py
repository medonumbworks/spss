#!/usr/bin/env python3
"""Longer annealing for the additive weight only: anneal_w.py weights.f32 iters runs seed T0 T1 out.txt"""
import sys, ctypes, numpy as np, time
L=ctypes.CDLL('/tmp/claude-0/s/825534497922/scratchpad/libpack.so'); L.anneal.restype=ctypes.c_double; L.anneal.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_int64,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
w=np.fromfile(sys.argv[1],dtype=np.float32).copy(); sc=float(w.max()); w/=sc; b=np.zeros(64,dtype=np.uint64); t=time.time()
v=L.anneal(w.ctypes.data,int(sys.argv[4]),int(float(sys.argv[2])),float(sys.argv[5]),float(sys.argv[6]),30,2,int(sys.argv[3]),b.ctypes.data)
S=[[i+1 for i in range(35) if int(m)>>i&1] for m in b[:30]]; open(sys.argv[7],'w').write("\n".join(f"{k+1} "+" ".join(map(str,s)) for k,s in enumerate(S))+"\n"); print(f"sum {v*sc:.6f} (scaled {v:.5f}) {time.time()-t:.0f}s")
