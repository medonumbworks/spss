"""ctypes wrapper of src/crowd.c; number indices are 0-based, subsets in colex order."""
import ctypes, numpy as np, os
from math import comb
from itertools import combinations
SP=os.environ.get('L6','/tmp/claude-0/s/825534497922/scratchpad/l6'); L=ctypes.CDLL(SP+'/libcrowd.so')
D=ctypes.c_double; P=lambda a: a.ctypes.data_as(ctypes.POINTER(D)); N3,N4,N5,N6=14190,148995,1221759,8145060
def forward(w,E,xr=0.,x31=0.,nth=4,Q=False):
    F3,F4,F5=np.zeros(N3),np.zeros(N4),np.zeros(N5); Z=D(); q=np.zeros(N6,np.float32) if Q else None
    L.forward(P(w),P(E),D(xr),D(x31),P(F3),P(F4),P(F5),ctypes.byref(Z),q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if Q else None,nth); return (Z.value,F3,F4,F5,q) if Q else (Z.value,F3,F4,F5)
def backward(w,E,G3,G4,G5,g0,xr=0.,x31=0.,nth=4):
    gt,gB=np.zeros(45),np.zeros((45,45)); a,b,c=D(),D(),D()
    L.backward(P(w),P(E),D(xr),D(x31),P(G3),P(G4),P(G5),D(g0),P(gt),P(gB),ctypes.byref(a),ctypes.byref(b),ctypes.byref(c),nth); return gt,gB,a.value,b.value,c.value
def gather(G3,G4,G5,nth=4): V=np.zeros(N6); L.gather(P(G3),P(G4),P(G5),P(V),nth); return V
def scatter(V,nth=4): F3,F4,F5=np.zeros(N3),np.zeros(N4),np.zeros(N5); L.scatter(P(np.ascontiguousarray(V,dtype=float)),P(F3),P(F4),P(F5),nth); return F3,F4,F5
def rank(T):
    T=np.sort(np.asarray(T),-1).astype(np.int64); r=np.zeros(T.shape[:-1],np.int64)
    for i in range(T.shape[-1]):
        x=T[...,i]; c=np.ones_like(x)
        for j in range(i+1): c=c*(x-j)//(j+1)
        r+=np.where(x>=i+1,c,0)
    return r
def subsets(X,k): return np.stack([X[...,list(c)] for c in combinations(range(6),k)],-2)
_all=None
def alltickets():
    """all tickets in colex order, 0-based, int8"""
    global _all
    if _all is None:
        A=np.array(list(combinations(range(45),6)),dtype=np.int8) ; o=np.argsort(rank(A)); _all=A[o]
    return _all
