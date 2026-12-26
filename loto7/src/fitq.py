"""Quadratic stand-in any = f(S2,S3) refitted on every stored packing (incl. those the optimiser found by exploiting the linear one)."""
import subprocess, json, sys, itertools, numpy as np, glob, os
SP=sys.argv[1]; q2={};q3={}; C='results/standin_cache.json'; cache=json.load(open(C)) if os.path.exists(C) else {}
for l in open('results/joint.txt'):
    v=list(map(int,l.split()))
    if v[0]==2: q2[v[1]]=v[2]
    else: q3[tuple(v[1:5])]=v[5]
R=[]
for f in sorted(sum([glob.glob(f'results/{d}/*.txt') for d in('pareto','band','cover','fast','long','sym','final')],[])):
    s=open(f).read(); 
    if s not in cache:
        m=[sum(1<<int(x) for x in l.split()[1:8]) for l in s.split('\n') if l.strip()]
        if len(m)!=30 or max((a&b).bit_count() for a,b in itertools.combinations(m,2))>2: cache[s]=None; continue
        c=lambda a: a.bit_count(); s2=sum(q2[c(a&b)] for a,b in itertools.combinations(m,2))/1e6; s3=sum(q3[(c(a&b),c(a&d),c(b&d),c(a&b&d))] for a,b,d in itertools.combinations(m,3))/1e6; cache[s]=[s2,s3,json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout)['any']/1e6]
    if cache[s]: R.append(cache[s])
json.dump(cache,open(C,'w')); A=np.unique(np.array(R),axis=0); x=(A[:,0]-450)/10; y=(A[:,1]-275)/20; e=A[:,2]; w=np.exp(-((e-176.5)/3)**2/2)
F=np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y]; b,*_=np.linalg.lstsq(F*np.sqrt(w)[:,None],e*np.sqrt(w),rcond=None); r=e-F@b; g=abs(e-176.5)<1.5
print("n",len(e),"coefficients",np.round(b,5).tolist(),"weighted residual sd %.4fM; sets with any 175-178M: sd %.4fM, worst %.3fM"%(np.sqrt((w*r*r).sum()/w.sum()),r[g].std(),abs(r[g]).max()))
open('results/coef.txt','w').write(','.join(repr(float(v)) for v in b))
