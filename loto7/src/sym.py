import subprocess, json, sys, numpy as np
from math import comb
SP=sys.argv[1]; w1=np.fromfile(f"{SP}/T_w1x.f32",dtype=np.float32); w3=np.fromfile(f"{SP}/T_w3x.f32",dtype=np.float32); u1=np.fromfile(f"{SP}/T_w1.f32",dtype=np.float32); u3=np.fromfile(f"{SP}/T_w3.f32",dtype=np.float32); w=(2*w1+10*w3); w[w3<-900]=-1000; w.astype(np.float32).tofile(f"{SP}/symw.f32"); rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t)))
for wt,lab in (("-","any prize only"),(f"{SP}/symw.f32","K1=2 K3=10")):
    print(lab)
    for o in (1,2,3,5,6,10,15):
        ps=[]; fs=[]
        for s in range(4): f=f"results/sym/o{o}_{'a' if wt=='-' else 'w'}_{s}.txt"; fs.append(f); open(f,'w').close(); ps.append(subprocess.Popen([f"{SP}/sym",str(o),str(s+1),str(int(6e6/o) if o>1 else 6000000),"0.15","0.002",wt,"0.137",f],stdout=subprocess.DEVNULL))
        for p in ps: p.wait()
        best=None
        for f in fs:
            S=[list(map(int,l.split()))[1:] for l in open(f) if l.strip()]
            if len(S)!=30: continue
            assert max(len(set(x)&set(y)) for i,x in enumerate(S) for y in S[:i])<=2
            e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout); a=sum(float(u1[rk(t)]) for t in S); b=sum(float(u3[rk(t)]) for t in S); v=e['any']/1e6+(0 if wt=='-' else 2*a+10*b)
            if best is None or v>best[0]: best=(v,e['any']/e['outcomes'],a,b,f)
        print(f"  group order {o:2d} ({30//o} base tickets): "+("no feasible start" if best is None else f"F {best[0]:.3f}M any {best[1]:.5f} w1 {best[2]:.3f} w3 {best[3]:.3f} {best[4]}"),flush=True)
