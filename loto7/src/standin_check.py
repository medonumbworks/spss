import subprocess, json, sys, itertools, numpy as np, glob
SP=sys.argv[1]; q2={};q3={}
for l in open('results/joint.txt'):
    v=list(map(int,l.split()))
    if v[0]==2: q2[v[1]]=v[2]
    else: q3[tuple(v[1:5])]=v[5]
R=[]
for f in sys.argv[2:]:
    m=[sum(1<<int(x) for x in l.split()[1:8]) for l in open(f) if l.strip()]; c=lambda a: a.bit_count()
    s2=sum(q2[c(a&b)] for a,b in itertools.combinations(m,2))/1e6; bad=0; s3=0
    for a,b,d in itertools.combinations(m,3):
        k=(c(a&b),c(a&d),c(b&d),c(a&b&d)); s3+=q3[k]/1e6
    e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout)['any']/1e6; R.append((s2,s3,e,f))
A=np.array([[r[0],r[1],r[2]] for r in R]); est=-.5097*A[:,0]+.2135*A[:,1]; off=(A[:,2]-est).mean()
for r,x in zip(R,est+off): print(f"{r[3]:34s} S2 {r[0]:.3f} S3 {r[1]:.3f} exact {r[2]:.3f} stand-in {x:.3f} diff {r[2]-x:+.3f}")
