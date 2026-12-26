#!/usr/bin/env python3
"""Write a model file for value.c / econ.c from the bootstrap fits: mkmodel.py out.txt boot_a.json [boot_b.json ...]  (average of the ticket probabilities)"""
import sys, json, numpy as np
J=[json.load(open(f)) for f in sys.argv[2:]]
with open(sys.argv[1],'w') as f:
    f.write(f"{len(J)}\n")
    for j in J: f.write(" ".join(repr(float(x)) for x in [j['eps']]+j['theta']+j['beta'])+"\n")
    f.write(" ".join(repr(float(x)) for x in np.mean([j['alpha'] for j in J],axis=0))+"\n")
