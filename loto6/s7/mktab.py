"""Tables per ticket (EUR, colex order): TOP = expected net from 6, 5+1 and 5; ALL = every tier. Excluded tickets (old winning sets, patterns; as in the first plan) get -1."""
import numpy as np; SP='/tmp/claude-0/s/825534497922/scratchpad/l6'
z=np.load(SP+'/tabT.npz'); ex=np.fromfile(SP+'/VT.f32',np.float32)<-1e8; top=z['v5']+z['v51']+z['v6']; low=z['v3']+z['v4']; print("excluded",ex.sum())
for n,a in (('TOP',top),('ALL',top+low),('LOW',low)): b=a.astype(np.float32).copy(); b[ex]=-1; b.tofile(SP+f'/{n}.f32'); g=a[~ex]; print(n,"mean %.6f sd %.6f max %.6f 99.9%% %.6f"%(a.mean(),a.std(),g.max(),np.quantile(g,.999)))
print("corr TOP-LOW %.3f"%np.corrcoef(top,low)[0,1]); i=np.argsort(-np.where(ex,-1,top))[:5]; print("P(alone) at the best TOP tickets",z['alone'][i])
