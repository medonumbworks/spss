#!/usr/bin/env python3
"""verify.py - independent check of a ticket set, NOT sharing code or method with eval.c.

Method: ticket-driven. For each ticket the winning (draw, bonus) outcomes are GENERATED from the ticket
(choose the hits inside the ticket and the misses outside), each draw is turned into its position in the
combinatorial number system, and the outcomes are marked in a table indexed by (draw position, bonus).
eval.c instead walks over all draws and compares every ticket with each draw.
Input: same file format as eval.c ("slip n1..n7" per line). Prints JSON with integer counts.
"""
import sys, json, itertools
from math import comb
import numpy as np
TIERS = ["7", "6+1", "6", "5+1", "5", "4+1", "4", "3+1", "0+1"]
def load(fn):
    rows = [list(map(int, l.split())) for l in open(fn) if l.strip()]
    return [r[0] for r in rows], [tuple(sorted(r[1:])) for r in rows]
def positions(rows):
    """colex position of each sorted 7-subset (numbers 1..V)"""
    pos = np.zeros(len(rows), dtype=np.int64)
    for i in range(7):
        tab = np.array([comb(v, i + 1) for v in range(64)], dtype=np.int64)
        pos += tab[rows[:, i] - 1]
    return pos
class Marker:
    def __init__(self, V):
        self.V = V; self.nd = comb(V, 7)
    def outcomes(self, t):
        """yield (tier index, linear outcome indices) for ticket t"""
        V = self.V; inside = np.array(t); outside = np.array([x for x in range(1, V + 1) if x not in t])
        for k in (0, 3, 4, 5, 6, 7):
            if 7 - k > len(outside): continue
            hl = list(itertools.combinations(range(7), k)); ml = list(itertools.combinations(range(len(outside)), 7 - k))
            hit = np.array(hl, dtype=np.int64).reshape(len(hl), k)
            mis = np.array(ml, dtype=np.int64).reshape(len(ml), 7 - k)
            for h in hit:
                left = [x for j, x in enumerate(t) if j not in set(h.tolist())]      # ticket numbers not drawn
                rows = np.empty((len(mis), 7), dtype=np.int64)
                rows[:, :k] = inside[h]
                rows[:, k:] = outside[mis]
                rows.sort(axis=1)
                base = positions(rows) * V
                plus = {7: None, 6: 1, 5: 3, 4: 5, 3: 7, 0: 8}[k]
                flat = {7: 0, 6: 2, 5: 4, 4: 6, 3: None, 0: None}[k]
                if plus is not None:                                   # bonus number lies on the ticket
                    for b in left: yield plus, base + (b - 1)
                if flat is not None:                                   # bonus lies outside ticket and outside draw
                    drawn_out = np.zeros((len(mis), len(outside)), dtype=bool)
                    np.put_along_axis(drawn_out, mis, True, axis=1)
                    r, c = np.nonzero(~drawn_out)
                    yield flat, base[r] + (outside[c] - 1)
def run(fn, V=35):
    slips, tickets = load(fn)
    mk = Marker(V); N = mk.nd * V; total = mk.nd * (V - 7)
    per_tier = [np.zeros(N, dtype=np.uint8) for _ in range(9)]
    labels = sorted(set(slips)); nwin = np.zeros(N, dtype=np.uint8); slipwins = np.zeros(N, dtype=np.uint8)
    for s in labels:
        won = np.zeros(N, dtype=bool)
        for lab, t in zip(slips, tickets):
            if lab != s: continue
            for tier, idx in mk.outcomes(t):
                per_tier[tier][idx] += 1          # indices are unique within one ticket and call
                nwin[idx] += 1; won[idx] = True
        slipwins += won
    out = {"V": V, "tickets": len(tickets), "slips": len(labels), "draws": mk.nd, "outcomes": total}
    out["tier_pairs"] = {n: int(a.sum(dtype=np.int64)) for n, a in zip(TIERS, per_tier)}
    out["tier_any"] = {n: int(np.count_nonzero(a)) for n, a in zip(TIERS, per_tier)}
    a7, a61, a6, a51, a5 = per_tier[:5]
    out["ev_7"] = int(np.count_nonzero(a7)); out["ev_6p1"] = int(np.count_nonzero(a61))
    out["ev_7_or_6p1"] = int(np.count_nonzero(a7 | a61)); x = a7 | a61 | a6
    out["ev_ge6"] = int(np.count_nonzero(x)); out["ev_ge5"] = int(np.count_nonzero(x | a51 | a5)); out["ev_any"] = int(np.count_nonzero(nwin))
    def hist(a, zero_total):
        h = np.bincount(a, minlength=1).astype(np.int64); h[0] -= N - zero_total; return [int(v) for v in h]
    out["multi"] = {n: hist(a, total) for n, a in zip(TIERS, per_tier)}
    out["winning_tickets_hist"] = hist(nwin, total)
    hs = hist(slipwins, total); hs += [0] * (len(labels) + 1 - len(hs))
    out["losing_slips_hist"] = hs[::-1]
    return out
if __name__ == "__main__":
    V = int(sys.argv[2]) if len(sys.argv) > 2 else 35
    print(json.dumps(run(sys.argv[1], V), indent=1))
