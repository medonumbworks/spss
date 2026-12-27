#!/usr/bin/env python3
"""Average value tables over many fitted crowd models (restartable: one .npz with running sums). Recency: numbers of the last draw get a lower weight, theta -= delta (delta ~ N(0.045,0.012), >=0).
usage: tables.py boot.jsonl out.npz u date_of_last_draw      out: mean and sd over models of V = v3+v4+v5+v51+v6, V without v6, alone, v6"""
import sys,time; sys.path.insert(0,'src'); from value import *
def last_numbers(date): al=pd.read_csv('data/draws.csv').set_index('date'); return al.loc[date,[f'n{i}' for i in range(1,7)]].values.astype(int)-1
if __name__=="__main__":
    f,out,u,date=sys.argv[1],sys.argv[2],float(sys.argv[3]),sys.argv[4]; d,D,W,uu=load(); L6=last_numbers(date); keys=['v3','v4','v5','v51','v6','alone']; S={k:np.zeros(N6) for k in keys}; tot2=np.zeros(N6); al2=np.zeros(N6); allV=[]; n=0; t=time.time()
    for l in open(f):
        r=json.loads(l); m=Model(D[:2],W[:2],uu[:2],r['groups'],extra=r['extra'],nth=4); x=np.array(r['x']); rng=np.random.default_rng([abs(r['seed']),7]); de=max(0,rng.normal(.045,.012)); x[L6]-=de; uu1=u*np.exp(rng.normal(0,.05))
        T=tables(x,m,uu1); 
        for k in keys: S[k]+=T[k]
        V=sum(T[k] for k in keys[:5]); tot2+=V*V; al2+=T['alone']**2; n+=1; allV.append(V.astype(np.float32)[::97]); print(r['name'],r['seed'],"mean V %.5f max %.5f sec %.0f"%(V.mean(),V.max(),time.time()-t),flush=True)
    M={k:(S[k]/n).astype(np.float32) for k in keys}; V=sum(S[k] for k in keys[:5])/n; sd=np.sqrt(np.maximum(tot2/n-V*V,0)); np.savez(out,V=V.astype(np.float32),sd=sd.astype(np.float32),alone_sd=np.sqrt(np.maximum(al2/n-(S['alone']/n)**2,0)).astype(np.float32),n=n,u=u,**M)
    C=np.corrcoef(np.array(allV)); print("correlation of the tables between models: min %.3f mean %.3f"%(C.min(),(C.sum()-n)/(n*n-n))); print("V mean %.5f sd over tickets %.5f max %.5f; mean model sd %.5f"%(V.mean(),V.std(),V.max(),sd.mean()))
