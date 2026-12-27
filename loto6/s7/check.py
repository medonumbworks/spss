#!/usr/bin/env python3
"""Provjera plana 24 + sistem 7 (python3 s7/check.py): valjan ulaz, C i Python broje sve ishode (8.145.060 x 39) za 31 raspisanu kombinaciju; sistem se dodatno broji izravno iz 7 brojeva. Izlazni kod 0 samo ako je sve jednako."""
import sys,os,json,subprocess,itertools,tempfile; from math import comb
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); bad=0; f=lambda x:f"{x:,}".replace(",",".")
def ck(ok,m):
    global bad; print(("PROLAZI  " if ok else "NE PROLAZI  ")+m); bad+=not ok
L=[tuple(map(int,l.split())) for l in open('s7/plan.txt') if l.strip()]; A=[x for x in L if len(x)==6]; S=[x for x in L if len(x)==7]
ck(len(A)==24 and len(S)==1 and len(L)==25,f"{len(A)} jednostavne kombinacije i {len(S)} sistem 7"); ck(all(len(set(x))==len(x) and min(x)>=1 and max(x)<=45 and list(x)==sorted(x) for x in L),"svi brojevi različiti i od 1 do 45")
T=A+list(itertools.combinations(S[0],6)); ck(len({frozenset(t) for t in T})==31,"31 različita kombinacija (24 + 7), cijena 31 x 0,25 = 7,75 EUR"); mo=max(len(set(a)&set(b)) for a,b in itertools.combinations(L,2)); ck(mo<=3,f"najviše zajedničkih brojeva između dvije stavke: {mo}"); print("         upotrijebljenih brojeva:",len(set(sum(L,()))))
import re
q=[tuple(map(int,m.group(1).split())) for m in re.finditer(r"^ *(?:\d+\.|S7:)((?: +\d+){6,7})$",open('s7/IZVJESTAJ.md').read(),re.M)] if os.path.exists('s7/IZVJESTAJ.md') else None
if q is not None: ck(q==L,"kombinacije u izvještaju iste su kao u s7/plan.txt")
d=tempfile.mkdtemp(); fn=d+'/t.txt'; open(fn,'w').write('\n'.join(' '.join(map(str,t)) for t in T)); subprocess.run(["gcc","-O3","-march=native","-fopenmp","-o",d+"/eval","src/eval.c"],check=True)
c=json.loads(subprocess.run([d+"/eval",fn],capture_output=True,text=True).stdout); p=json.loads(subprocess.run([sys.executable,"src/verify.py",fn],capture_output=True,text=True).stdout); N=comb(45,6)*39; ck(c['outcomes']==p['outcomes']==N,"ishoda ukupno: "+f(N))
mx={'6':31*39,'5+1':24*7*39+7*39+21*38*2,'5':(24*235+805)*39}  # u 5+1 ili bolje: šestica 31 kolo; za sistem 21*38 kola s 5 od 7, 2 od 39 dopunskih daje 5+1
for k,n in (('6','šestica'),('5+1','5+1 ili bolje'),('5','5 ili bolje'),('4','4 ili bolje'),('3','bilo koji dobitak')):
    x=c['cum'][k]; ok=x==p['cum'][k]; s=f"{n}: C {f(x)} = Python {f(p['cum'][k])} ishoda, {100*x/N:.6f} % = 1 : {f(round(N/x))}"
    if k in mx: ok&=x==mx[k]; s+=" (= dokazani maksimum)"
    ck(ok,s)
ck(c['pairs']==p['pairs'] and c['any']==p['any'],"broj dobitnih kombinacija po vrstama jednak: "+str(c['pairs']))
z=set(S[0]); w=[0,0]
for x in range(8): 
    if 6-x>=0: y=comb(7,x)*comb(38,6-x); w[0]+=y*(x>=5); w[1]+=y*(x>=3)
print("         sistem sam: 5 ili bolje",f(w[0]),"kola, bilo koji dobitak",f(w[1]),"kola"); print("SVE PROLAZI" if not bad else f"POGREŠAKA: {bad}"); sys.exit(bad>0)
