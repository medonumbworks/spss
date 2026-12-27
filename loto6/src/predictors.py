#!/usr/bin/env python3
"""Walk-forward test of number-picking methods on the 1,339 draws since 2010 of Loto 6 (6/45).
Every method sees only earlier draws and names 6 numbers; hits in the next draw are counted (expected 0.8 under chance).
Test period = draws 701..1339 (since 2019). Family-wise p-value: the same methods run on simulated fair histories (max |z| over methods)."""
import csv, sys, json, numpy as np
rows=list(csv.DictReader(open('data/draws.csv'))); X=np.zeros((len(rows),45)); 
for i,r in enumerate(rows):
    for k in range(1,7): X[i,int(r[f'n{k}'])-1]=1
START=700; sd1=np.sqrt(6*(6/45)*(39/45)*(39/44))
def methods(X,ml=True):
    n=len(X); C=np.vstack([np.zeros(45),np.cumsum(X,0)]); out={}
    tie=np.random.default_rng(7).random((n,45))*1e-6
    last=np.zeros((n+1,45)); 
    for t in range(n): last[t+1]=np.where(X[t]>0,0,last[t]+1)
    S={}
    for w in (10,30,100): S[f'hot{w}']=np.array([C[t]-C[max(0,t-w)] for t in range(n)])
    S['hot_all']=C[:n].copy()
    for k in list(S): S['cold'+k[3:]]=-S[k]
    S['overdue']=last[:n].copy(); S['recent']=-last[:n]; S['avoid_last']=-np.vstack([np.zeros(45),X[:-1]]); S['repeat_last']=-S['avoid_last']
    S['neighbours']=np.zeros((n,45)); S['neighbours'][1:,1:]+=X[:-1,:-1]; S['neighbours'][1:,:-1]+=X[:-1,1:]
    # Markov: score_i = sum_{j in previous draw} log P(i | j) with Dirichlet smoothing toward 1/5
    M=np.zeros((45,45)); N=np.zeros(45); mk=np.zeros((n,45))
    for t in range(1,n):
        if t>=2: M+=np.outer(X[t-2],X[t-1]); N+=X[t-2]
        P=(M+20*6/45)/(N[:,None]+20); mk[t]=X[t-1]@np.log(P)
    S['markov']=mk
    S['pairs']=np.array([ (X[max(0,t-200):t].T@X[max(0,t-200):t]@X[t-1]) if t else np.zeros(45) for t in range(n)])
    F=[S['hot10'],S['hot30'],S['hot100'],S['hot_all']/np.maximum(np.arange(n)[:,None],1),np.minimum(last[:n],30),np.vstack([np.zeros(45),X[:-1]]),mk]
    nb=np.zeros((n,45)); nb[1:,1:]+=X[:-1,:-1]; nb[1:,:-1]+=X[:-1,1:]; F.append(nb); F.append(np.tile(np.arange(45)/45.,(n,1)))
    F=np.stack(F,-1); mu=F[50:START].mean((0,1)); sdv=F[50:START].std((0,1))+1e-9; F=(F-mu)/sdv
    # ridge logistic regression refitted every 50 draws
    lr=np.zeros((n,45)); b=np.zeros(F.shape[-1]+1)
    for t in range(START,n):
        if (t-START)%50==0:
            A=F[50:t].reshape(-1,F.shape[-1]); A=np.c_[np.ones(len(A)),A]; y=X[50:t].reshape(-1); b=np.zeros(A.shape[1]); b[0]=np.log(6/39)
            for _ in range(8):
                p=1/(1+np.exp(-A@b)); g=A.T@(y-p)-np.r_[0,10*b[1:]]; H=(A*(p*(1-p))[:,None]).T@A+np.diag(np.r_[0,10*np.ones(len(b)-1)]); b+=np.linalg.solve(H,g)
        lr[t]=b[0]+F[t]@b[1:]
    S['logistic']=lr
    if ml:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        for nm,mkm in (('boosting',lambda:HistGradientBoostingClassifier(max_iter=60,learning_rate=.05,max_leaf_nodes=8,l2_regularization=5,random_state=1)),('forest',lambda:RandomForestClassifier(150,min_samples_leaf=50,n_jobs=2,random_state=1))):
            s=np.zeros((n,45))
            for t in range(START,n,100):
                m=mkm().fit(F[50:t].reshape(-1,F.shape[-1]),X[50:t].reshape(-1)); e=min(n,t+100); s[t:e]=m.predict_proba(F[t:e].reshape(-1,F.shape[-1]))[:,1].reshape(-1,45)
            S[nm]=s
    for k,s in S.items():
        pick=np.argsort(-(s+tie),1)[:,:6]; h=np.take_along_axis(X,pick,1).sum(1)[START:]; out[k]=h
    return out
R=methods(X); m=len(X)-START; se=sd1/np.sqrt(m)
print(f"test draws {m}, chance level 0.8000 hits, standard error {se:.4f}")
Z={k:(h.mean()-.8)/se for k,h in R.items()}
for k in sorted(Z,key=lambda k:-Z[k]): print(f"  {k:10s} mean hits {R[k].mean():.4f}  z {Z[k]:+.2f}  draws with >=4 hits {int((R[k]>=4).sum())} (chance {m*11350/8145060:.2f})")
nsim=int(sys.argv[1]) if len(sys.argv)>1 else 200; rng=np.random.default_rng(20261226); mx=[]; mxp=[]; base=[k for k in Z if k not in('boosting','forest')]
for s in range(nsim):
    Y=np.zeros_like(X); idx=np.argsort(rng.random(X.shape),1)[:,:6]; np.put_along_axis(Y,idx,1,1); q=methods(Y,ml=False); z=[(h.mean()-.8)/se for h in q.values()]; mx.append(max(z))
obs=max(Z[k] for k in base); print(f"best of the {len(base)} non-tree methods: z {obs:+.2f}; share of {nsim} fair simulated histories with a best z at least as large: {np.mean(np.array(mx)>=obs):.3f}")
json.dump(dict(z=Z,p_family=float(np.mean(np.array(mx)>=obs)),nsim=nsim),open('results/predictors.json','w'))
