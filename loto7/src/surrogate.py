import numpy as np, glob, json, itertools, subprocess, sys
SP=sys.argv[1]; q2={};q3={}
for l in open('results/joint.txt'):
    v=list(map(int,l.split())); 
    if v[0]==2: q2[v[1]]=v[2]
    else: q3[tuple(v[1:5])]=v[5]
S1=30*521180*28; X=[];Y=[];N=[]
def stats(T):
    m=[sum(1<<x for x in t) for t in T]; c=lambda a: a.bit_count(); s2=sum(q2[c(a&b)] for a,b in itertools.combinations(m,2)); s3=0
    for a,b,d in itertools.combinations(m,3): s3+=q3[(c(a&b),c(a&d),c(b&d),c(a&b&d))]
    return s2,s3
fs=[f for f in glob.glob('results/*/*.txt') if len(open(f).read().split('\n')[0].split())==8]
for f in fs:
    T=[tuple(map(int,l.split()))[1:8] for l in open(f) if l.strip()]
    if len(T)!=30 or max((len(set(a)&set(b)) for a,b in itertools.combinations(T,2)))>2: continue
    e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout); s2,s3=stats(T); X.append((s2,s3)); Y.append(e['any']); N.append(f)
X=np.array(X,float);Y=np.array(Y,float); A=np.c_[np.ones(len(Y)),(X-X.mean(0))/1e6]; b,*_=np.linalg.lstsq(A,Y,rcond=None); r=Y-A@b
print("pairs only:",end=" "); A2=A[:,:2]; b2,*_=np.linalg.lstsq(A2,Y,rcond=None); print("residual sd",round((Y-A2@b2).std()),"of spread",round(Y.std()))
print("pairs+triples: coefficients per outcome",b[1:]/1e6,"residual sd",round(r.std()),"n",len(Y)); 
for n,x,y,z in sorted(zip(N,X,Y,r),key=lambda a:-a[2]): print(f"{n:34s} S2 {x[0]/1e6:8.2f}M S3 {x[1]/1e6:7.2f}M any {y/188286560:.5f} resid {z:9.0f}")
