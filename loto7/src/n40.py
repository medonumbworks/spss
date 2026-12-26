#!/usr/bin/env python3
"""Search for 40 tickets: ann3 (N=40) on the pair+triple stand-in, refitted on exact counts after every round; cryptographic seeds; log in results/n40/log.jsonl.
usage: n40.py SP F1 F3 end_time_utc(HH:MM) iters"""
import sys, os, json, glob, secrets, subprocess, itertools, time, datetime as dt, numpy as np
from math import comb
SP,F1,F3,END,IT=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4],sys.argv[5]; LAST={5,9,26,30,31,33,34}; LOG="results/n40/log.jsonl"; N=40
w1=np.fromfile(f"{SP}/T_w1x.f32",dtype=np.float32); w3=np.fromfile(f"{SP}/T_w3x.f32",dtype=np.float32); rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t)))
q2={};q3={}
for l in open('results/joint.txt'):
    v=list(map(int,l.split()))
    if v[0]==2: q2[v[1]]=v[2]/1e6
    else: q3[tuple(v[1:5])]=v[5]/1e6
def ev(f):
    S=[list(map(int,l.split()))[1:] for l in open(f) if l.strip()]; e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout); m=[sum(1<<x for x in t) for t in S]; c=int.bit_count
    P={(i,j):c(m[i]&m[j]) for i in range(N) for j in range(i+1,N)}; s2=sum(q2[v] for v in P.values()); s3=sum(q3[(P[i,j],P[i,k],P[j,k],c(m[i]&m[j]&m[k]))] for i,j,k in itertools.combinations(range(N),3))
    return dict(file=f,any=e['any'],p_any=e['any']/188286560,w1=sum(float(w1[rk(t)]) for t in S),w3=sum(float(w3[rk(t)]) for t in S),overlap=max(P.values()),max_last=max(len(set(t)&LAST) for t in S),s2=s2,s3=s3)
D=[json.loads(l) for l in open(LOG)] if os.path.exists(LOG) else []
X=[e for d in D for e in d['sets']]; ok=lambda e: e['w1']>=F1-1e-3 and e['w3']>=F3-2e-3 and e['overlap']<=2
def fit():
    A=np.array([[e['s2'],e['s3'],e['any']/1e6] for e in X]); x=(A[:,0]-805)/10; y=(A[:,1]-670)/20; t=A[:,2]; top=np.sort(t)[-min(12,len(t)):].mean(); w=np.exp(-((t-top)/1.5)**2/2)+.02
    F=np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y]; R=np.diag([0,.02,.02,.5,.5,.5]); b=np.linalg.solve((F*w[:,None]).T@F+R,(F*w[:,None]).T@t); return b,float(np.sqrt((w*(t-F@b)**2).sum()/w.sum()))
def run(jobs,tag,note):
    """jobs: list of (coef,T0,T1,iters,start,variant)"""
    ps=[]
    for i,(co,T0,T1,it,st,var) in enumerate(jobs):
        s=secrets.randbits(62); o=f"results/n40/{tag}_{i}"; suf="_t" if var=="t" else ""; ps.append((s,o,subprocess.Popen([f"{SP}/ann40","results/joint.txt",f"{SP}/T_w1x{suf}.f32",f"{SP}/T_w3x{suf}.f32",",".join(repr(float(v)) for v in co),"1.8","0","0",str(F1),"8",str(F3+.002),"14",str(it),str(T0),str(T1),"1",str(s),o]+([st] if st else []),stdout=subprocess.DEVNULL,env=dict(os.environ,OMP_NUM_THREADS="1"))))
    for p in ps: p[2].wait()
    s=[ev(f"{o}_0.txt") for _,o,_ in ps]; X.extend(s); open(LOG,'a').write(json.dumps(dict(tag=tag,note=note,F1=F1,F3=F3,jobs=[dict(seed=p[0],coef=list(map(float,j[0])),T0=j[1],T1=j[2],iters=j[3],start=j[4],variant=j[5]) for p,j in zip(ps,jobs)],sets=s))+"\n")
    print(tag," ".join(f"{j[5]}:{e['p_any']:.5f}{'' if ok(e) else '*'}" for e,j in zip(s,jobs)),flush=True); return s
t0=time.time(); r=len(D)
if not X:
    for k,cs in enumerate((((-3,1),(-3,2),(-3,2.5),(-2,0)),((-3,1.7),(-2.5,1.2),(-3.5,2.2),(-1.5,.5)))): run([((183,a,b,0,0,0),.1,.003,2e7,None,"u") for a,b in cs],f"c{k}","calibration of the stand-in"); r+=1
    print("calibration",round(time.time()-t0),"s",flush=True)
while dt.datetime.now(dt.timezone.utc).strftime("%H:%M")<END:
    b,sd=fit(); good={v:sorted((e for e in X if ok(e) and (v=="u" or e['max_last']<=2)),key=lambda e:-e['any']) for v in "ut"}
    if r%2==0 or not good['t'] or not good['u']: jobs=[(b,.12,.002,IT,None,v) for v in "utut"]
    else: jobs=[(b,T,.0015,IT,good[v][0]['file'],v) for v,T in (("u",.05),("t",.05),("u",.03),("t",.03))]
    run(jobs,f"r{r}","random start" if jobs[0][4] is None else "refinement"); r+=1; g={v:max((e for e in X if ok(e) and (v=="u" or e['max_last']<=2)),key=lambda e:e['any'],default=None) for v in "ut"}
    print("   fit sd %.3fM"%sd," best "+" ".join(f"{v} {e['p_any']:.5f} w1 {e['w1']:.3f} w3 {e['w3']:.3f} {e['file']}" for v,e in g.items() if e),round(time.time()-t0),"s",flush=True)
