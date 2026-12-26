#!/usr/bin/env python3
"""Weight files from the value table: mkw.py value.bin excl.bin outprefix  ->  _w1 (P50_61 x 1e6), _w3 (net EUR per ticket, all tiers), each also with excluded tickets at -1e30/-1000"""
import sys, numpy as np
from math import comb
NC=comb(35,7); NM=["P50_61","net61","net6","net51","net5","net41","net4","net31","net01","net7","popularity"]
f=np.fromfile(sys.argv[1],dtype=np.float32).reshape(11,NC); ex=np.fromfile(sys.argv[2],dtype=np.uint8).astype(bool); o=sys.argv[3]
w1=(f[0]*1e6).astype(np.float32); w3=f[1:10].astype(np.float64).sum(0).astype(np.float32); w1.tofile(o+"_w1.f32"); w3.tofile(o+"_w3.f32")
for n,w in (("w1",w1),("w3",w3)): v=w.copy(); v[ex]=-1000; v.tofile(o+f"_{n}x.f32")
print("mean w1 %.5f w3 %.5f; allowed max w1 %.5f w3 %.5f"%(w1.mean(),w3.mean(),w1[~ex].max(),w3[~ex].max()))
