#!/usr/bin/env python3
"""Second-chance part of criterion 1 for every way to split 30 combinations into slips (exact for disjoint/independent wins is not needed:
expected losing slips = sum over slips of P(all combinations on the slip lose)). Upper bound: a slip loses with probability <= 1-p1 (one combination)."""
from math import comb
NC=comb(35,7); p1=521180/NC; print(f"one combination: P(no prize) = {1-p1:.6f}")
for slips,per in ((30,1),(15,2),(10,3),(6,5),(5,6),(3,10),(1,30)): print(f"{slips:2d} slips x {per:2d}: expected losing slips {slips*(1-p1)**per:7.3f} (independent random combinations)   ratio to 3x10: {slips*(1-p1)**per/(3*(1-p1)**10):.2f}")
