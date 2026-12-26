#!/usr/bin/env python3
"""Choice of the 4 tickets: exact best sum of R for overlap <= 4, band 1 %, then pick4.c.  usage: plus4_pick.py SP band slack last(2 = at most 2 numbers of the last draw, 7 = any)"""
import sys, json, subprocess, numpy as np
SP,band,slack,last=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); Z=np.load(SP+"/rob.npz"); T=Z['T'].astype(int); R=Z['R']; A=Z['A']; X=np.array([sum(1<<(int(x)-1) for x in t) for t in T],dtype=np.uint64)
def best(k,lim,ok):
    J0=np.nonzero(ok)[0]; J0=J0[np.argsort(-R[J0])]; top=[-1,None]
    def rec(ch,s,J):
        q=k-len(ch)
        if q==1:
            if len(J) and s+R[J[0]]>top[0]: top[0]=s+R[J[0]]; top[1]=ch+[int(J[0])]
            return
        for i in range(len(J)-q+1):
            if s+R[J[i:i+q]].sum()<=top[0]: break
            nx=J[i+1:]; rec(ch+[int(J[i])],s+R[J[i]],nx[np.bitwise_count(X[nx]&X[J[i]])<=lim])
    rec([],0.,J0); return top
P=[set(map(int,l.split()[1:])) for l in open('final/plan_28.txt')]; mx=np.array([max(len(p&set(t)) for p in P) for t in T.tolist()]); la=np.array([len({5,9,26,30,31,33,34}&set(t)) for t in T.tolist()])
ref=best(4,4,la<=7); print("exact best mean R, overlap <= 4: %.1f"%(ref[0]/4),[T[i].tolist() for i in ref[1]])
for lim in (3,4):
    b=best(4,lim,(mx<=lim)&(la<=last)); print(f"  overlap <= {lim}, last draw <= {last}: %.1f"%(b[0]/4),[T[i].tolist() for i in b[1]])
F=(1-band)*ref[0]; t3=best(3,4,la<=7)[0]; need=F-t3; print("band %.1f %%: sum >= %.1f; a member needs R >= %.1f; lowest value in the list %.1f"%(100*band,F,need,R.min()))
ok=np.nonzero((R>=need)&(la<=last))[0]; ok=ok[np.argsort(-R[ok])]; open(SP+"/pc.txt","w").write("".join("%.4f %s\n"%(R[i]," ".join(map(str,T[i]))) for i in ok))
r=subprocess.run([SP+"/pick4",SP+"/played28.txt",SP+"/pc.txt","4",f"{float(F):.6f}",str(slack),"0","0"],capture_output=True,text=True); print(r.stderr.strip()); print(r.stdout.strip())
