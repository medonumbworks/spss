"""Tests of sa7: (a) overlap formula against counting all draws; (b) true optimum for 1 system + 2, 3 tickets and for 3, 4 tickets alone (sharing <=3, and <=1) by exhaustive search with proven cut-offs."""
import numpy as np,json,subprocess,itertools,secrets,sys; from math import comb; sys.path.insert(0,'src'); from finaleval import masks
SP='/tmp/claude-0/s/825534497922/scratchpad/l6'; V=np.fromfile(SP+'/TOP.f32',np.float32); M=masks(); bc=np.bitwise_count
mk=lambda t: np.uint64(sum(1<<(x-1) for x in t))
def both(a,b,c): return sum(comb(c,i)*comb(a-c,x)*comb(b-c,y)*comb(45-a-b+c,6-i-x-y) for i in range(c+1) for x in range(a-c+1) for y in range(b-c+1) if i+x>=3 and i+y>=3 and i+x+y<=6)
for a,b in (((1,2,3,4,5,6),(1,2,3,10,11,12)),((1,2,3,4,5,6,7),(6,7,20,21,22,23)),((1,2,3,4,5,6,7),(7,8,9,10,11,12))): print("both win: counted",int(((bc(M&mk(a))>=3)&(bc(M&mk(b))>=3)).sum()),"formula",both(len(a),len(b),len(set(a)&set(b))))
o=np.argsort(-V)[:6000]; tm=M[o]; tv=V[o].astype(float); b=np.fromfile(SP+'/sys.bin',np.dtype([('a','u1',7),('v','<f4')])); sm=(np.uint64(1)<<b['a'].astype(np.uint64)).sum(1).astype(np.uint64); sv=b['v'].astype(float); so=np.argsort(-sv); sm,sv=sm[so],sv[so]
def best(start,used,K,L,off,LB):
    """max sum of K tickets from list compatible with masks in used; tickets sorted by value"""
    res=[LB]
    def rec(cand,k,s):
        if k==0: res[0]=max(res[0],s); return
        for z in range(len(cand)):
            i=cand[z]
            if s+tv[cand[z:z+k]].sum()<=res[0]+1e-9: return
            nx=cand[z+1:]; rec(nx[bc(tm[nx]&tm[i])<=L],k-1,s+tv[i])
    c=np.arange(len(tm)); 
    for u in used: c=c[bc(tm[c]&u)<=L]
    rec(c,K,off); return res[0]
def sa(K,sy,L): r=json.loads(subprocess.run([SP+'/sa7',SP+'/TOP.f32',str(K),str(sy),str(L),'0',str(secrets.randbits(60)),'9','3'],capture_output=True,text=True).stdout); return r['F']
from concurrent.futures import ThreadPoolExecutor
J=[(2,1,3),(3,1,3),(2,1,1),(3,0,3),(4,0,3),(3,0,1)]
with ThreadPoolExecutor(4) as p: A=list(p.map(lambda j: sa(*j),J))
for (K,sy,L),a in zip(J,A):
    if sy:
        LB=0
        for m,v in zip(sm,sv):
            if v+K*tv[0]<=LB: break
            LB=best(None,[m],K,L,v,LB)
        safe=LB-sv[0]-(K-1)*tv[0]>=tv[-1] and LB-K*tv[0]>=.388
    else: LB=best(None,[],K,L,0,0); safe=LB-(K-1)*tv[0]>=tv[-1]
    print("K %d system %d share<=%d: true optimum %.7f (cut-offs safe: %s) annealing %.7f  %s"%(K,sy,L,LB,safe,a,"OK" if abs(LB-a)<2e-6 else "MISS"),flush=True)
