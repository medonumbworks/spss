#!/usr/bin/env python3
"""Other ways to spend 5 EUR when only the chance of >=100,000 EUR before tax in one draw counts. All inputs are listed; est. = estimate."""
from math import comb,exp
N=comb(45,6); al6=.982134; jk=33000; aj=exp(-jk/1e6); pt=al6/N; pj=aj/1e6
rows=[]
def add(n,p,c): rows.append((n,p,c))
add("Loto 6: 20 combinations",20*pt,5.); add("Loto 6: 16 combinations + 1 Joker",16*pt+pj,5.); add("Loto 6: 12 combinations + 2 Jokers",12*pt+2*pj,5.); add("Loto 6: 4 combinations + 4 Jokers (two slips with 2 each)",4*pt+4*pj,5.)
add("Loto 6: 20 combinations + 1 Joker",20*pt+pj,6.); add("Loto 6: 20 combinations + 2 Jokers",20*pt+2*pj,7.)
N7=comb(35,7); w7=sum(comb(7,k)*comb(28,7-k) for k in (4,5,6,7))
# Loto 7 (7/35 + bonus from 28, 1 EUR per combination): seven = 1,000,000 EUR. Second chance: in every draw one losing slip is drawn; its owner may spin a wheel with 60 fields, 7 of them pay 100,000 EUR (sources L18-L21), so 7/60 is the wheel, not the frequency of the draw. The 6+1 prize is not counted.
lose=.9224       # share of losing one-combination slips, 1-(sum of winning outcomes)/(N7*28)
hand={"7":1,"6+1":7,"6":189,"5+1":567,"5":7371,"4+1":12285,"4":102375,"3+1":102375,"0+1":296010}; lose=1-sum(hand.values())/N7
for S in (13000,40437,53100):
    p=lose*(7/60)/(S+1)+1/N7; add(f"Loto 7: 5 slips with one combination each, second-chance draw among {S} other losing slips (est.)",5*p,5.)
b=rows[0][1]
for n,p,c in rows: print(f"{n:100s} cost {c:.0f} EUR  1 in {1/p:>9,.0f}   {p/b:.2f} x the 20 combinations")
print("losing share of a one-combination Loto 7 slip %.4f"%lose)
