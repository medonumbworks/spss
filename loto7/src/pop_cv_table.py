import json,glob,collections,sys
r=collections.defaultdict(dict)
for f in glob.glob('results/popcv/[!c]*.json'):
    j=json.load(open(f)); r[(",".join(j['groups']) or 'none',j['tau'],j['taub'])][j['fold']]=j
print(f"{'features':34s} tau  taub folds  test NB log-lik (sum of folds)   test sd of log(W/mu): 5, 4+1, 4, 3+1, 0+1")
rows=[]
for k,v in r.items():
    if set(v)>=set('012'):
        ll=sum(v[f]['test'][0] for f in '012'); sd={t:sum(v[f]['test'][1][t] for f in '012')/3 for t in ('5','4+1','4','3+1','0+1')}
        rows.append((ll,k,sd,[v[f]['test'][0] for f in '012']))
for ll,k,sd,fl in sorted(rows,reverse=True): print(f"{k[0]:34s} {k[1]:.2f} {k[2]:.2f}  3   {ll:10.1f}  {fl}  "+" ".join(f"{t}:{x:.3f}" for t,x in sd.items()))
print("incomplete:",[ (k[0],sorted(v)) for k,v in r.items() if not set(v)>=set('012')])
