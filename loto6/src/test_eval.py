#!/usr/bin/env python3
"""Tests of eval.c and verify.py: hand-derived values, random sets, sets with heavy overlap, and brute force on a sample of draws."""
import sys,json,subprocess,random,itertools,os; sys.path.insert(0,'src'); import verify
SP=os.environ.get('L6','/tmp/claude-0/s/825534497922/scratchpad/l6')
def c(T,name='t'): open(f'{SP}/{name}.txt','w').write("\n".join(" ".join(map(str,t)) for t in T)+"\n"); return json.loads(subprocess.run([SP+'/eval',f'{SP}/{name}.txt'],capture_output=True,text=True,check=True).stdout)
ok=True
def chk(b,s):
    global ok; ok&=b; print("PASS" if b else "FAIL",s)
o=c([(3,11,19,22,38,44)]); p=verify.count([(3,11,19,22,38,44)])
want={'6':1*39,'5+1':6*39,'5':228*39,'4':11115*39,'3':182780*39}; chk(o['pairs']==want==p['pairs'] and o['any']==want==p['any'],"one combination: 1, 6, 228, 11,115, 182,780 draws (x 39 bonus numbers) in C and Python")
chk(o['outcomes']==8145060*39,"8,145,060 x 39 = 317,657,340 outcomes")
r=random.Random(7); sets=[("20 random",[tuple(sorted(r.sample(range(1,46),6))) for _ in range(20)])]
sets.append(("20 inside 9 numbers (heavy overlap)",r.sample(list(itertools.combinations(range(1,10),6)),20))); sets.append(("wheel: 7 of 7 numbers",list(itertools.combinations(range(3,10),6))))
sets.append(("5 common numbers",[(1,2,3,4,5,x) for x in range(6,26)])); sets.append(("20 inside 14 numbers",[tuple(sorted(r.sample(range(30,44),6))) for _ in range(20)]))
for nm,T in sets:
    T=list(dict.fromkeys(T)); a=c(T); b=verify.count(T); chk(a==b,f"C = Python for {nm} ({len(T)} tickets), any prize {a['cum']['3']/a['outcomes']*100:.4f} %")
    n=len(T); chk(a['hits']==[n*x for x in (3262623,3454542,1233765,182780,11115,234,1)],f"   hit pairs = {n} x single combination")
a=c([(1,2,3,4,5,x) for x in range(6,26)]); chk(a['cum']['6']==20*39,"   20 different tickets: jackpot 20 draws")
# hand check for two tickets: disjoint pair shares 400 draws with >=3 hits, pair with one common number 3,700
for T,w in ((((1,2,3,4,5,6),(7,8,9,10,11,12)),400),(((1,2,3,4,5,6),(6,7,8,9,10,11)),3700)): x=c(T); chk(x['nwin'][2]==w*39,f"pair with {len(set(T[0])&set(T[1]))} common numbers: {x['nwin'][2]//39} draws win twice (by hand {w})")
print("ALL PASS" if ok else "SOME FAIL"); sys.exit(not ok)
