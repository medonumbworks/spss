"""Fit exact any-prize counts of the stored sets on S2 (pairs winning together) and S3 (triples winning together)."""
import json, itertools, numpy as np
q2={};q3={}
for l in open('results/joint.txt'):
    v=list(map(int,l.split()))
    if v[0]==2: q2[v[1]]=v[2]
    else: q3[tuple(v[1:5])]=v[5]
X=[];Y=[];K=[]
for r in json.load(open('results.json'))['runs']:
    if r['score']['max_overlap']>2: continue
    m=[sum(1<<int(x) for x in l.split()[1:8]) for l in open(r['file']) if l.strip()]; c=lambda a: a.bit_count(); s2=sum(q2[c(a&b)] for a,b in itertools.combinations(m,2)); s3=sum(q3[(c(a&b),c(a&d),c(b&d),c(a&b&d))] for a,b,d in itertools.combinations(m,3)); X.append((s2/1e6,s3/1e6)); Y.append(r['score']['any_outcomes']/1e6); K.append(r['score']['p_any'])
X=np.array(X);Y=np.array(Y);K=np.array(K)
for lab,g in (("all sets",K>0),("sets between 0.925 and 0.950",(K>.925)&(K<.95))):
    A=np.c_[np.ones(g.sum()),X[g]-X[g].mean(0)]; b,*_=np.linalg.lstsq(A,Y[g],rcond=None); e=Y[g]-A@b; A1=A[:,:2]; b1,*_=np.linalg.lstsq(A1,Y[g],rcond=None)
    print(f"{lab}: n {g.sum()}  pairs+triples slope {b[1]:.4f} {b[2]:.4f} residual sd {e.std():.4f}M ({100*e.std()/188.29:.3f} pp) | pairs only slope {b1[1]:.4f} residual sd {(Y[g]-A1@b1).std():.4f}M")
