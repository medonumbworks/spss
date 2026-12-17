import secrets, subprocess, itertools, json
from math import comb
from collections import Counter
EXE="./loto_cover"; N=20; n,k=45,6; TOT=comb(n,k)
def sa(seed,NT,T,moves):
    out=subprocess.run([EXE,"sa",str(seed),str(NT),str(T),str(moves)],capture_output=True,text=True,check=True).stdout.split("\n")
    hdr=out[0].split(); tks=[tuple(map(int,l.split())) for l in out[1:] if l.strip()]
    return int(hdr[3]),tks
def ev(tks):
    out=subprocess.run([EXE,"eval"],input="\n".join(" ".join(map(str,t)) for t in tks),capture_output=True,text=True,check=True).stdout
    return {l.split()[0]:int(l.split()[1]) for l in out.split("\n") if l}
p4=sum(comb(6,h)*comb(39,6-h) for h in (4,5,6))/TOT
p5=sum(comb(6,h)*comb(39,6-h) for h in (5,6))/TOT
# restarts
runs=[]
for r in range(10):
    seed=secrets.randbits(63)|1; c,t=sa(seed,N,4,20000); runs.append((c,t)); print("restart",r,"cov",c)
bc=max(c for c,_ in runs); tied=[t for c,t in runs if c==bc]
best=secrets.choice(tied); print("tied best runs:",len(tied))
# checks
assert len(best)==N and len(set(best))==N
assert all(len(set(t))==6 and all(1<=x<=45 for x in t) for t in best)
e=ev(best)
assert e["total"]==TOT and e["ge4"]==bc
rand=[]
for _ in range(20):
    s=set()
    while len(s)<N: s.add(tuple(sorted(secrets.SystemRandom().sample(range(1,46),6))))
    rand.append(ev(list(s)))
use=Counter(x for t in best for x in t)
ov=Counter(len(set(a)&set(b)) for a,b in itertools.combinations(best,2))
res=dict(tickets=[sorted(t) for t in best],exact=e,p4_single=p4,p5_single=p5,
  bound4=N*p4,bound5=N*p5,
  rand_ge4=sum(r["ge4"] for r in rand)/20/TOT, rand_ge5=sum(r["ge5"] for r in rand)/20/TOT,
  rand_ge4_min=min(r["ge4"] for r in rand)/TOT, rand_ge4_max=max(r["ge4"] for r in rand)/TOT,
  usage={v:use.get(v,0) for v in range(1,46)}, usage_hist=Counter(use.get(v,0) for v in range(1,46)),
  overlap=dict(ov))
print(json.dumps(res,indent=1,default=str))
# orientation check: 16 tickets, 3+
c3,t3=sa(secrets.randbits(63)|1,16,3,4000); e3=ev(t3)
print("orient 16x 3+:",e3["ge3"]/TOT*100,"bound",16*194130/TOT*100)
