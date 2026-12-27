#!/usr/bin/env python3
"""float32 value table for sa.c. usage: mkv.py tab.npz out.f32"""
import sys; sys.path.insert(0,'src'); from crowdlib import *; from exclude import mask
V=np.load(sys.argv[1])['V'].copy(); V[mask()]=-1e9; V.astype(np.float32).tofile(sys.argv[2])
