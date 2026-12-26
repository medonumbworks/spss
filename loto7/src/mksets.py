#!/usr/bin/env python3
"""mksets.py out.txt name=file:slips ...   (slips: 1 = each ticket on its own slip, 3 = ten per slip; file 'randSEED' = NT (default 40) random tickets)"""
import os, sys, numpy as np
NT=int(os.environ.get('NT','40')); o=open(sys.argv[1],'w'); names=[]
for k,a in enumerate(sys.argv[2:]):
    n,f=a.split('='); f,s=f.rsplit(':',1)
    if f.startswith('rand'): rng=np.random.default_rng(int(f[4:])); S=[sorted((rng.choice(35,7,replace=False)+1).tolist()) for _ in range(NT)]
    else: S=[list(map(int,l.split()))[1:8] for l in open(f) if l.strip()]
    for i,t in enumerate(S): print(k,(i+1) if s=='1' else i//10+1,*t,file=o)
    names.append(n)
open(sys.argv[1]+'.names','w').write("\n".join(names))
