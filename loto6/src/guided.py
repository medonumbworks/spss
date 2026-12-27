#!/usr/bin/env python3
"""Guided search near the LP optimum. usage: guided.py tab.npz lp.npz lam tag seeds seconds [gapcut] [opt3|opt2] [restarts]"""
import sys,subprocess,json,os; sys.path.insert(0,'src'); from lpbound import *; from exclude import mask; from search import log
from concurrent.futures import ThreadPoolExecutor
def prepare(tab,lp,path,cut=.006):
    V=np.load(tab)['V'].astype(np.float32).copy(); V[mask()]=-1e9; z=np.load(lp); Pm,M,sig=z['Pm'],z['M'],float(z['sig']); n,b,ix,sc=list_ge(V,Pm,M,sig-cut,cap=4000000); ix=ix[np.argsort(-sc)]; sc=np.sort(sc)[::-1]; A=alltickets()[ix].astype(np.int64)
    c=np.zeros(len(ix),dtype=[('m','u8'),('v','f8'),('g','f8')]); c['m']=(1<<A).sum(1); c['v']=V[ix]; c['g']=sc-sig; c.tofile(path); return len(ix),float(z['bound'])
if __name__=="__main__":
    tab,lp,lam,tag,seeds,sec=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],[int(x) for x in sys.argv[5].split(',')],sys.argv[6]; f=f'{SP}/cand2_{tag}_{lam}.bin'; n,bound=prepare(tab,lp,f,float(sys.argv[7]) if len(sys.argv)>7 else .006); print("candidates",n,"bound",bound,flush=True)
    prog=sys.argv[8] if len(sys.argv)>8 else 'opt3'; nr=sys.argv[9] if len(sys.argv)>9 else '1'
    def run(s): r=json.loads(subprocess.run([SP+'/'+prog,f,str(n),'20',lam,str(s),sec,nr],capture_output=True,text=True).stdout); r.update(tag=tag,method={'opt3':'large-neighbourhood exact refill','opt2':'LP-guided ruin-recreate'}[prog],sec1=float(sec),ncand=n,bound=bound,lam=float(lam),seed=s); return r
    with ThreadPoolExecutor(4) as p:
        for r in p.map(run,seeds): log(r); print("seed %d F %.6f (%.3f %% below the bound) sum V %.5f pairs %d iter %d"%(r['seed'],r['F'],100*(1-r['F']/bound),r['sumV'],r['pairs'],r['iter']),flush=True)
    os.remove(f)
