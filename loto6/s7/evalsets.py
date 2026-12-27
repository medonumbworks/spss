"""usage: evalsets.py sets.json shard nshards out.jsonl  : exact expected net per tier for each set under each of the 30 crowd models (own tickets share pools)"""
import sys,json,itertools; sys.path.insert(0,'src'); import finaleval as FE; from finaleval import *
S=json.load(open(sys.argv[1])); i,n=int(sys.argv[2]),int(sys.argv[3]); orig=FE.crowdmodels
def part(f,date):
    for j,x in enumerate(orig(f,date)):
        if j%n==i: yield x
FE.crowdmodels=part; ex=lambda S: np.array([t for s in S for t in (itertools.combinations(s,6) if len(s)==7 else [s])]); R=FE.evaluate({k:ex(v) for k,v in S.items()},'results/boot.jsonl',1095.,'2026-12-24')
open(sys.argv[4],'a').write(''.join(json.dumps(dict(set=k,shard=i,k=j,**{a:float(b) for a,b in e.items()}))+'\n' for k,L in R.items() for j,e in enumerate(L)))
