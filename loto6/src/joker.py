#!/usr/bin/env python3
"""Joker side bet: exact by walking all 1,000,000 draws. Prizes from the last digit: 2, 10, 80, 800, 8000, >=100000 EUR; 1 EUR per number."""
import numpy as np, math, json
def net(g): g=np.asarray(g,float); return g-(.10*np.clip(g-100,0,1400)+.15*np.clip(g-1500,0,2500)+.20*np.clip(g-4000,0,66000)+.30*np.clip(g-70000,0,None))
P=np.array([0,2,10,80,800,8000,100000.]); D=np.arange(10**6)
def match(x):                       # number of matching digits counted from the last digit
    m=np.zeros(10**6,int); ok=np.ones(10**6,bool)
    for k in range(1,7): ok&=(D%10**k==x%10**k); m+=ok
    return m
a=match(123456); c=np.bincount(a,minlength=7); print("one number: draws with exactly 0..6 matching digits",c.tolist())
b=match(654321); any2=((a>0)|(b>0)).sum(); s=match(123466); print("two numbers with different last digits: any prize",any2,"of 1,000,000; same last digit:",((a>0)|(s>0)).sum()); print("two random numbers: %.4f"%(.9*any2/1e6+.1*((a>0)|(s>0)).sum()/1e6))
# Joker 6 pool is shared: numbers sold per draw estimated from own-pool growth / frequency of wins
for n in (20000,33000,50000,70000):
    al=math.exp(-n/1e6); share=sum(math.exp(-n/1e6)*(n/1e6)**k/math.factorial(k)*float(net(1e5/(1+k))) for k in range(6))
    print(f"other Joker numbers {n}: P(alone | win) {al:.4f}  P(>=100,000) per number {al/1e6:.3e}  expected net per number {(c[1:6]*net(P[1:6])).sum()/1e6+share/1e6:.4f} EUR (gross with 100,000 alone {(c*P).sum()/1e6:.4f})")
print("net of 100,000:",float(net(1e5)),"net of 150,000:",float(net(1.5e5)),"net of 200,000:",float(net(2e5)),"net of 7,000:",float(net(7e3)),"net of 8,000:",float(net(8e3)))
