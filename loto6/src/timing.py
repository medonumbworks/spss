#!/usr/bin/env python3
"""Which draw: chance of >=100,000 EUR per draw for 20 combinations at different jackpot levels, and how long the levels take. u = 1,055 EUR (mean of the last year), S = 178 u."""
import sys; sys.path.insert(0,'src'); from crowdfit import *; from math import exp
from value import net
d,D,W,u=load(); um=u[-104:].mean(); S=178*um; q=1-exp(-S/N6); pool0=4*u[d.index[d.w6>0][-1]+1:].sum(); print("u %.0f, combinations %.0f, chance that somebody wins the jackpot in one draw %.4f (1 in %.0f); own pool now %.0f"%(um,S,q,1/q,pool0))
for pop,name in ((1.,'average ticket'),(.7876,'plan (popularity 0.788 from P(alone) 0.98213)')):
    lam=S/N6*pop; p0,p1=exp(-lam),lam*exp(-lam); print(name)
    for J in (150000,200000,250000,300000,400000):
        k=int(J//100000); P=sum(exp(-lam)*lam**i/__import__('math').factorial(i) for i in range(k)); nt=sum(exp(-lam)*lam**i/__import__('math').factorial(i)*float(net(J/(1+i))) for i in range(6))
        print("   jackpot %d: P(>=100,000 | hit) %.5f -> 20 combinations 1 in %.0f; expected net size of the jackpot win %.0f EUR (alone %.0f)"%(J,P,N6/20/P,nt,net(J)))
print("levels: draws needed without a win, chance to get there, expected number of draws until the level is on offer (including restarts at zero pool)")
for J in (150000,200000,250000,300000):
    a=int(np.ceil(max(0,J-pool0)/(4*um))); b=int(np.ceil(J/(4*um))); pa=(1-q)**(a-1); T0=(1-(1-q)**(b-1))/q/(1-q)**(b-1)+1; Ta=(1-(1-q)**(a-1))/q+pa+(1-pa)*T0; print("   %d: %d th draw from now (%.0f weeks), chance that nobody wins before it %.3f, expected wait %.0f draws (%.0f weeks)"%(J,a,a/2,pa,Ta,Ta/2))
be=None
import datetime as dt; a=int(np.ceil((200000-pool0)/(4*um))); x=[dt.date(2026,12,27)+dt.timedelta(i) for i in range(400)]; x=[y for y in x if y.weekday() in (3,6)]; print("first draw whose own pool can offer 200,000:",x[a-1] if a else x[0],"(draw number",a,"from 27 Dec 2026); 150,000 is passed at",x[int(np.ceil((150000-pool0)/(4*um)))-1])
print("value of waiting for 200,000 per play (20 combinations): %.3f EUR"%(20/N6*(146000-111400)))
