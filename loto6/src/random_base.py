#!/usr/bin/env python3
"""20 random different combinations: exact averages over all possible sets (hypergeometric, same for every draw) and a check with 300 sets counted by src/eval.c."""
import subprocess,json,os,secrets,random; from fractions import Fraction as F; from math import comb
SP=os.environ.get('L6','/tmp/claude-0/s/825534497922/scratchpad/l6'); N=comb(45,6); K=20
def pnone(w): 
    r=F(1)
    for i in range(K): r*=F(N-w-i,N-i)
    return r
T={'6':F(1),'5+1 or better':F(7),'5 or better':F(235),'4 or better':F(11350),'any prize':F(194130)}
out={}
for k,w in T.items():
    p=1-pnone(int(w)); out[k]=float(p); print(f"{k:15s} average over all sets of 20 different combinations: {float(p)*100:.6f} %  = 1 in {1/float(p):,.1f}")
rng=random.Random(12345); s={k:0 for k in ('6','5+1','5','4','3')}; lo=1; hi=0; m=300; v=[]
for r in range(m):
    S=set()
    while len(S)<K: S.add(tuple(sorted(rng.sample(range(1,46),6))))
    f=f'{SP}/rb.txt'; open(f,'w').write('\n'.join(' '.join(map(str,t)) for t in S)); e=json.loads(subprocess.run([SP+'/eval',f],capture_output=True,text=True).stdout)
    for k in s: s[k]+=e['cum'][k]/e['outcomes']/m
    v.append(e['cum']['3']/e['outcomes'])
print("300 random sets counted exactly:",{k:round(x*100,6) for k,x in s.items()},"any prize: lowest %.4f highest %.4f"%(min(v),max(v))); json.dump(out,open('results/random_base.json','w'))
