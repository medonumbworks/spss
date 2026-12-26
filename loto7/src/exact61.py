"""Exact check of the 6+1 channel (no sampling): every one of the tickets x 7 x 28 winning outcomes; crowd model from mc_check.py, not from econ.c.
usage: exact61.py model.txt S J P61 u plan.txt 1 1"""
import sys, math
src=open('src/mc_check.py').read(); exec(src[:src.index("t0=time.time(); tot=0")])
a=AL["6+1"]; rank=lambda t: sum(math.comb(x-1,k+1) for k,x in enumerate(sorted(t))); lines=[l for l in open(sf) if l.strip()]; p50=nt=0; tot=NC*28; k50=int(P61//50000)
for l in lines:
    t=[int(x) for x in l.split()[1:8]]; out=[x for x in range(1,36) if x not in t]
    for b in t:                                   # b = my number that comes as the bonus; the other six are drawn
        six=[x for x in t if x!=b]
        for y in out:                             # y = the seventh drawn number, not on my ticket
            D=six+[y]; lam=S*sum(float(P32[rank([z for z in D if z!=d]+[b])]) for d in D)   # expected other 6+1 winners: replace one drawn number by the bonus
            r=1/a if a>0 else None; pn=lambda n: math.exp(math.lgamma(n+r)-math.lgamma(r)-math.lgamma(n+1)+r*math.log(r/(r+lam))+n*math.log(lam/(r+lam))) if r else math.exp(-lam)*lam**n/math.factorial(n)
            pr=[pn(n) for n in range(12)]; p50+=sum(pr[:k50]); nt+=sum(p*net(P61/(n+1)) for n,p in enumerate(pr))
print(f"6+1 exact in Python: P(prize >= 50,000) {p50/tot:.6e}   expected net {nt/tot:.5f} EUR")
