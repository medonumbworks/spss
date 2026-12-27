import json,sys,collections,numpy as np
R=collections.defaultdict(list)
for l in open(sys.argv[1]): r=json.loads(l); R[(r['name'],r['tau'],r['taub'],r['eps'])].append(r)
rows=[(sum(sum(x['test_ll']) for x in v),k,v) for k,v in R.items() if len(v)==3]; b=max(r[0] for r in rows)
for s,k,v in sorted(rows,key=lambda r:-r[0]): t=np.sum([x['test_ll'] for x in v],0); print(f"{str(k):58s} held-out log-lik {s:9.1f} (to best {s-b:7.1f})  tiers 3/4/5 {t.round(1).tolist()}  sd tier 3 {np.mean([x['sd3'] for x in v]):.4f} eps {np.mean([x['eps_fit'] for x in v]):.2f} kappa {np.mean([x['kappa'] for x in v]):.1f} sec {np.mean([x['sec'] for x in v]):.0f}")
