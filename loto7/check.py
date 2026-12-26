#!/usr/bin/env python3
"""Provjera konačnog plana: python3 check.py [final/plan.txt]
1) ulaz: 25 različitih valjanih kombinacija (7 različitih brojeva 1-35), svaka na svom listiću;
2) broji sve ishode dvaput: C (src/eval.c, prolazi kroz svih 6.724.520 izvlačenja x 28 dopunskih) i Python (src/verify.py, druga metoda, bez zajedničkog koda);
3) uspoređuje cijele brojeve za svaku vrstu dobitka i svaki događaj, te s vrijednostima izvedenima ručno.
Izlazni kod 0 samo ako je sve jednako."""
import sys, os, json, subprocess, itertools, tempfile
from math import comb
H=os.path.dirname(os.path.abspath(__file__)); fn=sys.argv[1] if len(sys.argv)>1 else f"{H}/final/plan.txt"; bad=[]; NT=int(os.environ.get('BROJ','25')); MP=int(os.environ.get('PRESJEK','2'))   # PRESJEK: najveći dopušteni broj zajedničkih brojeva (2 za plan od 25 i 28; 3 za svih 32)
def check(ok,msg):
    print(("PROLAZI  " if ok else "NE PROLAZI  ")+msg,flush=True)
    if not ok: bad.append(msg)
rows=[list(map(int,l.split())) for l in open(fn) if l.strip()]; slips=[r[0] for r in rows]; T=[tuple(r[1:]) for r in rows]
check(len(T)==NT,f"broj kombinacija: {len(T)}"); check(all(len(t)==7 and len(set(t))==7 and min(t)>=1 and max(t)<=35 for t in T),"svaka ima 7 različitih brojeva od 1 do 35"); check(len({frozenset(t) for t in T})==NT,f"različitih kombinacija: {len({frozenset(t) for t in T})}")
check(len(set(slips))==NT,f"listića: {len(set(slips))} (po jedna kombinacija na svakom)"); mo=max(len(set(a)&set(b)) for a,b in itertools.combinations(T,2)); check(mo<=MP,f"najviše zajedničkih brojeva u paru kombinacija: {mo}")
import re; R=f"{H}/IZVJESTAJ.md"
if len(sys.argv)<2 and os.path.exists(R):
    q=[tuple(map(int,m.group(1).split())) for m in re.finditer(r"^ *\d+\.((?: +\d+){7})$",open(R).read(),re.M)]; check(q==T,f"kombinacije u izvještaju iste su kao u final/plan.txt ({len(q)})")
tmp=tempfile.mkdtemp(); subprocess.run(["gcc","-O3","-march=native","-fopenmp","-o",f"{tmp}/eval",f"{H}/src/eval.c","-lm"],check=True)
pc=subprocess.Popen([f"{tmp}/eval",fn],stdout=subprocess.PIPE,text=True); pp=subprocess.Popen([sys.executable,f"{H}/src/verify.py",fn],stdout=subprocess.PIPE,text=True); c=json.loads(pc.communicate()[0]); p=json.loads(pp.communicate()[0])
check(pc.returncode==0 and pp.returncode==0,"oba programa završila bez pogreške"); N=comb(35,7)*28; check(c["outcomes"]==p["outcomes"]==N,f"ishoda ukupno: {N:,}".replace(",","."))
pad=lambda v,n: list(v)+[0]*(n-len(v)); same=lambda u,v: pad(u,max(len(u),len(v)))==pad(v,max(len(u),len(v)))
hand={"7":1,"6+1":7,"6":189,"5+1":567,"5":7371,"4+1":12285,"4":102375,"3+1":102375,"0+1":296010}; f=lambda x:f"{x:,}".replace(",",".")
print(f"\n{'vrsta':<6}{'parovi C':>14}{'parovi Python':>15}{f'ručno {NT}x':>14}   {'ishodi s barem 1: C':>20}{'Python':>14}{'vjerojatnost':>14}  jednako")
for t,h in hand.items():
    a,b,m=c["tier_pairs"][t],p["tier_pairs"][t],NT*h*28; x,y=c["tier_any"][t],p["tier_any"][t]; ok=a==b==m and x==y and same(c["multi"][t],p["multi"][t]); print(f"{t:<6}{f(a):>14}{f(b):>15}{f(m):>14}   {f(x):>20}{f(y):>14}{100*x/N:>13.6f}%  {'DA' if ok else 'NE'}")
    if not ok: bad.append("vrsta "+t)
print()
for k,n in (("ev_7","sedmica"),("ev_6p1","6+1"),("ev_ge6","šestica ili bolje"),("ev_ge5","petica ili bolje"),("ev_any","bilo koji dobitak")): check(c[k]==p[k],f"{n}: C {f(c[k])} = Python {f(p[k])} ishoda, {100*c[k]/N:.6f} %")
if MP<=2: check(c["ev_ge6"]==NT*197*28 and c["ev_ge5"]==NT*8135*28,f"6 ili bolje i 5 ili bolje jednaki su dokazanoj gornjoj granici ({NT} x 197 i {NT} x 8.135 izvlačenja)")
else:      # presjek 3: 6 ili bolje i dalje mora biti na granici; 5 ili bolje mora biti jednako trećem, izravnom prebrojavanju (popis svih izvlačenja s barem 5 pogodaka za svaku kombinaciju)
    check(c["ev_ge6"]==NT*197*28,f"6 ili bolje jednako je dokazanoj gornjoj granici ({NT} x 197 izvlačenja)"); check(c["tier_any"]["6"]==NT*189*28,f"vrsta 3 (točno 6): nijedna se dva dobitka ne preklapaju, {NT} x 5.292 = {f(NT*189*28)} ishoda, 1 : {N/(NT*189*28):.1f}")
    U=set()
    for t in T:
        o=[x for x in range(1,36) if x not in t]
        for k in (5,6,7):
            for a in itertools.combinations(t,k):
                m=sum(1<<x for x in a); U.update(m|sum(1<<x for x in b) for b in itertools.combinations(o,7-k))
    n3=sum(len(set(a)&set(b))==3 for a,b in itertools.combinations(T,2)); check(c["ev_ge5"]==len(U)*28,f"5 ili bolje: izravni popis daje {f(len(U))} izvlačenja (granica {f(NT*8135)}, parova s 3 zajednička broja: {n3}, gubitak {f(NT*8135-len(U))})")
    nb=[tuple(map(int,m.group(1).split())) for m in re.finditer(r"^ *((?:\d+ +){6}\d+) *$",open(R).read(),re.M)]; check(set(T[25:])<=set(nb),f"dodatne kombinacije {[' '.join(map(str,t)) for t in T[25:]]} navedene su u izvještaju")
lc,lp=c["losing_slips_hist"],p["losing_slips_hist"]; check(same(lc,lp),"raspodjela broja nedobitnih listića jednaka"); L=sum(i*v for i,v in enumerate(lc))/N; wc,wp=c["winning_tickets_hist"],p["winning_tickets_hist"]; check(same(wc,wp),"raspodjela broja dobitnih kombinacija jednaka")
s1=sum(hand.values()); check(sum(i*v for i,v in enumerate(lc))==NT*(comb(35,7)-s1)*28,f"očekivani broj nedobitnih listića: {L:.6f} (= {NT} x (1 - {f(s1)}/6.724.520))")
print("\n"+("SVE PROLAZI: C i Python daju iste cijele brojeve za svih 9 vrsta." if not bad else f"POGREŠKE: {len(bad)}: {bad}")); sys.exit(1 if bad else 0)
