#!/usr/bin/env python3
"""Exact evaluation (econ.c) of the final 40 tickets for the coming draws and for the 2,000,000 cap phase. usage: draws40.py SP plan.txt out.json"""
import sys, json, subprocess
SP,F,O=sys.argv[1:4]; sc=json.load(open('results/scenarios.json'))['draws']; J=[]
for d in ("2026-12-26","2026-12-30","2027-01-02","2027-01-06"):
    x=sc[d]; J.append((d,"6+1 neosvojen",x['S'],x['J'],x['P61'],x['u'],x['NL'],x['p_pool_unwon_before']))
    if d!="2026-12-26": J.append((d,"6+1 osvojen prije",x['S'],x['J'],50000,x['u'],x['NL'],1-x['p_pool_unwon_before']))
S=160500; J.append(("faza 2 mil.","6+1 = 300.000 (pretpostavka)",S,2000000,300000,round(.0045098*S,1),round(S/3.26),1.0))
subprocess.run([sys.executable,'src/mksets.py',f'{SP}/plan40.txt',f'plan={F}:1'],check=True); out=[]
for d,n,s,j,p,u,nl,w in J:
    e=json.loads(subprocess.run([f"{SP}/econ",f"{SP}/mbag.txt",str(s),str(j),str(p),str(u),str(nl),"9820",f"{SP}/plan40.txt"],capture_output=True,text=True,check=True).stdout)['sets'][0]; out.append(dict(draw=d,note=n,weight=w,S=s,J=j,P61=p,u=u,NL=nl,res=e)); print(d,n,f"w {w:.3f}",{k:v for k,v in e.items() if not isinstance(v,(dict,list))},flush=True); json.dump(out,open(O,'w'),indent=1)
