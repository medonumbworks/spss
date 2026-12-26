#!/usr/bin/env python3
"""Second, independent computation of the averaged tier 3 amount (direct6.c is the first): exact6.py functions, crowd tables built here from the model parameters, cautious floors applied per outcome.
usage: exact6_models.py S u tickets.txt model"""
import sys, json; ARG=sys.argv[:]; sys.argv=["exact6.py",ARG[1],ARG[2],ARG[3]]
src=open('src/exact6.py').read(); exec(src[:src.index('if __name__=="__main__":')])
nm=ARG[4]; W=json.load(open('results/plus4/floor_weights.json')); IX=[index([int(x) for x in l[1:8]]) for l in L]
def crowd(nm):
    if nm=="bag":
        F=open(SP+"/mbag.txt").read().split("\n"); m=int(F[0]); rows=[np.array(list(map(float,l.split()))) for l in F[1:1+m]]; AL=list(map(float,F[1+m].split())); return probs(rows),AL[1],AL[2]
    J=json.load(open(f"results/plus4/models/{nm}.json")); b=dict(zip(J['names'],J['beta'])); t=T.astype(int); s=np.zeros(NC); th=np.array(J['theta'])
    for i in range(7): s+=th[t[:,i]]
    for k,v in b.items():
        x=np.zeros(NC)
        if k.startswith("pd"):
            g=int(k[2:])
            for i in range(7):
                for j in range(i): x+=(t[:,i]-t[:,j])==g
        elif k.startswith("gap"):
            g=int(k[3:])
            for i in range(6): x+=(t[:,i+1]-t[:,i])==g
        elif k=="run3":
            for i in range(5): x+=((t[:,i+1]-t[:,i])==1)&((t[:,i+2]-t[:,i+1])==1)
        elif k=="samerow10":
            for i in range(7):
                for j in range(i): x+=(t[:,i]//10)==(t[:,j]//10)
        elif k=="samecol10":
            for i in range(7):
                for j in range(i): x+=(t[:,i]%10)==(t[:,j]%10)
        else: raise SystemExit("unknown feature "+k)
        s+=v*x
    s=np.exp(s); return J['eps']/NC+(1-J['eps'])*s/s.sum(),J['alpha'][1],J['alpha'][2]
P,a6,a51=crowd(nm); lo=S*189/NC; out=[]
for ix in IX:
    I6,I51,own=ix; Wt=P[I6]; l6=S*(Wt.sum((1,2))[:,None]-Wt.sum(1)); l51=S*(P[I51]*DG).sum((1,3)); ok=np.ones(l6.shape,bool); ok[np.arange(len(own)),own]=False; l6=l6[ok]; l51=l51[ok]; assert len(l6)==5292; r=[]
    for f in W['floors']:
        x=np.maximum(l6,f*lo); p6=nb(x,a6,60); p51=nb(l51,a51,60); k=np.arange(60); m=np.arange(60); g=np.where((m[None]>0)&(13*m[None]<3*(k[:,None]+1)),16*u/(k[:,None]+1+m[None]),13*u/(k[:,None]+1)); r.append((float(np.einsum('ok,om,km->o',p6,p51,net(g)).mean()),float(x.mean()),float(p6[:,0].mean())))
    out.append(r)
json.dump(out,open(f"results/plus4/py_{nm}.json","w")); print(nm,[[round(x[0],2) for x in r] for r in out])
