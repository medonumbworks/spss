import sys,json; sys.path.insert(0,'src'); from finaleval import *
T=np.loadtxt('final/plan.txt',dtype=int); f='results/boot.jsonl'
for n,u,da in (('as planned',1095,'2026-12-24'),('last draw other numbers (as if 20 Dec was the last draw)',1095,'2026-12-20'),('sales 15 % lower',930,'2026-12-24'),('sales 30 % higher',1424,'2026-12-24')):
    R=evaluate({'p':T},f,u,da,limit=6)['p']; m=lambda z: np.mean([e[z] for e in R]); print(f"{n}: net {m('net'):.4f} EUR, P(alone) {m('alone'):.4f}",flush=True)
