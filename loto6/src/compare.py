#!/usr/bin/env python3
"""Paired comparison of the best sets along the trade-off curve over all fitted models. usage: compare.py boot.jsonl u date tag [stride]"""
import sys,json; sys.path.insert(0,'src'); from finaleval import *
f,u,date,tag=sys.argv[1],float(sys.argv[2]),sys.argv[3],sys.argv[4]; L=json.load(open('results.json')); S={}
for l in sorted({r['lam'] for r in L if r['tag']==tag}): r=max((r for r in L if r['tag']==tag and r['lam']==l),key=lambda r:r['F']); S[f"lam {l:g}"]=np.array(r['tickets'])
for r in L:
    if r['tag']=='D' and r['lam']==0 and tag!='T': S[r['method']]=np.array(r['tickets'])
for i,r in enumerate(r for r in L if r['tag']=='P' and tag=='T'): S[f"polished {i+1} (lam {r['lam']:g})"]=np.array(r['tickets'])
rng=np.random.default_rng(5); rn=[]
for i in range(3): rn.append(np.array([np.sort(rng.choice(45,6,replace=False))+1 for _ in range(20)])); S[f'random {i+1}']=rn[-1]
R=evaluate(S,f,u,date); base=np.mean([[e['net'] for e in R[f'random {i+1}']] for i in range(3)],0); b0=np.array([e['net'] for e in R['lam 0']])
print(f"{'set':32s} net EUR (sd over models)   minus lam 0 (paired sd)   any prize  net|win  per winning ticket  P(alone|6)  mean 3 / 4 / 5")
out={}
for k in S:
    n=np.array([e['net'] for e in R[k]]); g=lambda z: np.mean([e[z] for e in R[k]]); d=n-b0; print(f"{k:32s} {n.mean():.4f} ({n.std():.4f})   {d.mean():+.4f} ({d.std():.4f})   {100*g('pany'):.4f} %  {g('net_given_win'):.3f}  {g('net_per_winning_ticket'):.3f}  {g('alone'):.4f}  {g('mean3'):.3f} / {g('mean4'):.2f} / {g('mean5'):.0f}",flush=True); out[k]=dict(tickets=S[k].tolist(),net=n.tolist(),pany=g('pany'),alone=g('alone'))
json.dump(out,open(f'results/compare_{tag}.json','w'))
