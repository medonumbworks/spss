"""Published payouts of 309 draws: what tier 3 and 4 tickets of the plan (system written out as 7 tickets) would have been paid, against the average ticket. These draws were also used to fit the model."""
import sys,itertools; sys.path.insert(0,'src'); from crowdfit import *
d,D,W,u=load(); L=[tuple(map(int,l.split())) for l in open('s7/plan.txt')]; T=np.array([t for s in L for t in itertools.combinations(s,6)]) -1; X=np.zeros((len(D),45),int); X[np.arange(len(D))[:,None],D]=1; Y=np.zeros((len(T),45),int); Y[np.arange(len(T))[:,None],T]=1; H=X@Y.T; print("tickets",len(T),"draws",len(D))
for k,c,cnt in ((3,'p3',182780),(4,'p4',11115)): n=(H==k).sum(1); g=(n*d[c].values).sum(); print(f"{k} hits: {n.sum()} times (expected {len(D)*len(T)*cnt/N6:.1f}); mean published prize when hit {g/n.sum():.3f} EUR, average of all draws {d[c].mean():.3f} EUR, ratio {g/n.sum()/d[c].mean():.3f}")
print("5 hits:",int((H==5).sum()),"expected %.2f"%(len(D)*len(T)*234/N6)); 
