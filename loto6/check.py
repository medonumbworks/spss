#!/usr/bin/env python3
"""Provjera konačnog plana: python3 check.py [final/plan.txt]
1) ulaz: 20 različitih valjanih kombinacija (6 različitih brojeva 1-45), svaki par dijeli najviše 1 broj, iste su u izvještaju;
2) broji sve ishode dvaput: C (src/eval.c, prolazi kroz svih 8.145.060 izvlačenja x 39 dopunskih) i Python (src/verify.py, druga metoda, bez zajedničkog koda);
3) uspoređuje cijele brojeve za svaku vrstu dobitka, s ručno izvedenima i s dokazanim gornjim granicama.
Izlazni kod 0 samo ako je sve jednako."""
import sys, os, json, subprocess, itertools, tempfile, re
from math import comb
H=os.path.dirname(os.path.abspath(__file__)); fn=sys.argv[1] if len(sys.argv)>1 else f"{H}/final/plan.txt"; bad=[]; NT=20; f=lambda x:f"{x:,}".replace(",",".")
def check(ok,msg):
    print(("PROLAZI  " if ok else "NE PROLAZI  ")+msg,flush=True)
    if not ok: bad.append(msg)
T=[tuple(map(int,l.split())) for l in open(fn) if l.strip()]
check(len(T)==NT,f"broj kombinacija: {len(T)}"); check(all(len(t)==6 and len(set(t))==6 and min(t)>=1 and max(t)<=45 for t in T),"svaka ima 6 različitih brojeva od 1 do 45"); check(len({frozenset(t) for t in T})==NT,f"različitih kombinacija: {len({frozenset(t) for t in T})}")
mo=max(len(set(a)&set(b)) for a,b in itertools.combinations(T,2)); check(mo<=1,f"najviše zajedničkih brojeva u paru kombinacija: {mo}"); print(f"         upotrijebljenih brojeva: {len(set(sum(T,())))}; nedostaju {sorted(set(range(1,46))-set(sum(T,())))}")
R=f"{H}/IZVJESTAJ.md"
if len(sys.argv)<2 and os.path.exists(R):
    q=[tuple(map(int,m.group(1).split())) for m in re.finditer(r"^ *\d+\.((?: +\d+){6})$",open(R).read(),re.M)]; check(q==T,f"kombinacije u izvještaju iste su kao u final/plan.txt ({len(q)})")
tmp=tempfile.mkdtemp(); subprocess.run(["gcc","-O3","-march=native","-fopenmp","-o",f"{tmp}/eval",f"{H}/src/eval.c"],check=True)
pc=subprocess.Popen([f"{tmp}/eval",fn],stdout=subprocess.PIPE,text=True); pp=subprocess.Popen([sys.executable,f"{H}/src/verify.py",fn],stdout=subprocess.PIPE,text=True); c=json.loads(pc.communicate()[0]); p=json.loads(pp.communicate()[0])
check(pc.returncode==0 and pp.returncode==0,"oba programa završila bez pogreške"); N=comb(45,6)*39; check(c["outcomes"]==p["outcomes"]==N,f"ishoda ukupno: {f(N)}")
hand={"6":39,"5+1":6*39,"5":228*39,"4":11115*39,"3":182780*39}
print(f"\n{'vrsta':<5}{'parovi C':>14}{'parovi Python':>15}{'ručno 20x':>14}   {'ishodi s barem 1: C':>20}{'Python':>14}{'vjerojatnost':>14}  jednako")
for t,h in hand.items():
    a,b,m=c["pairs"][t],p["pairs"][t],NT*h; x,y=c["any"][t],p["any"][t]; ok=a==b==m and x==y; print(f"{t:<5}{f(a):>14}{f(b):>15}{f(m):>14}   {f(x):>20}{f(y):>14}{100*x/N:>13.6f}%  {'DA' if ok else 'NE'}")
    if not ok: bad.append("vrsta "+t)
print(); mx={"6":39,"5+1":7*39,"5":235*39,"4":11350*39}
for k,n in (("6","šestica"),("5+1","5+1 ili bolje"),("5","5 ili bolje"),("4","4 ili bolje"),("3","bilo koji dobitak")):
    x=c["cum"][k]; ok=x==p["cum"][k]; s=f"{n}: C {f(x)} = Python {f(p['cum'][k])} ishoda, {100*x/N:.6f} %"
    if k in mx: ok&=x==NT*mx[k]; s+=" (= dokazani najveći mogući iznos)"
    check(ok,s)
pad=lambda v,n: list(v)+[0]*(n-len(v)); same=lambda u,v: pad(u,max(len(u),len(v)))==pad(v,max(len(u),len(v)))
check(c["hits"]==p["hits"] and same(c["nwin"],p["nwin"]) and same(c["n3"],p["n3"]),"raspodjela pogodaka i broja dobitnih kombinacija po kolu jednaka: "+", ".join(f"{i}: {100*v/N:.4f} %" for i,v in enumerate(c["nwin"])))
print("\n"+("SVE PROLAZI: C i Python daju iste cijele brojeve za svih 5 vrsta." if not bad else f"POGREŠKE: {len(bad)}: {bad}")); sys.exit(1 if bad else 0)
