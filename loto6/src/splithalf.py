#!/usr/bin/env python3
"""Split-half test: optimise on the value table fitted on one half of the draws, measure the gain over the average ticket with the table fitted on the other half."""
import sys,json,subprocess; sys.path.insert(0,'src'); from crowdlib import *; from exclude import mask
ex=mask(); T=[np.load(f'{SP}/tabh{i}.npz')['V'].astype(float) for i in (1,2)]; base=[t.mean() for t in T]; print("correlation of the two tables over all tickets: %.3f"%np.corrcoef(*T)[0,1])
for i in (0,1): W=T[i].astype(np.float32).copy(); W[ex]=-1e9; W.tofile(f'{SP}/Vh{i}.f32')
P=[(i,l,subprocess.Popen([SP+'/sa',f'{SP}/Vh{i}.f32','20',l,'1','25','2'],stdout=subprocess.PIPE,text=True)) for i in (0,1) for l in ('0','8e-7')]
for i,l,p in P:
    r=json.loads(p.communicate()[0]); ix=rank(np.array(r['tickets'])-1); a=T[i][ix].sum()/base[i]/20-1; b=T[1-i][ix].sum()/base[1-i]/20-1; print(f"optimised on half {i+1}, lam {l}: gain over the average ticket on the same half {100*a:.1f} %, on the other half {100*b:.1f} %, retained {b/a:.2f}")
