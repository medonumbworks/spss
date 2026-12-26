#!/usr/bin/env python3
"""Tests of the evaluator: hand-derived single-ticket counts, pair-count identity, C vs Python equality on several ticket sets."""
import json, subprocess, sys, random, os, time
from math import comb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify
EVAL, TMP = sys.argv[1], sys.argv[2]
NAMES = ["7","6+1","6","5+1","5","4+1","4","3+1","0+1"]
HAND = dict(zip(NAMES, [1, 7, 189, 567, 7371, 12285, 102375, 102375, 296010]))
def c(fn): return json.loads(subprocess.run([EVAL, fn], capture_output=True, text=True, check=True).stdout)
def write(rows, fn):
    with open(fn, "w") as f:
        for s, t in rows: f.write(f"{s} " + " ".join(map(str, t)) + "\n")
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, flush=True)
rng = random.Random(20261226)
one = f"{TMP}/t_one.txt"; write([(1, sorted(rng.sample(range(1, 36), 7)))], one)
r = c(one)
check("draws = 6,724,520 and outcomes = 6,724,520 x 28", r["draws"] == 6724520 == comb(35, 7) and r["outcomes"] == 6724520 * 28)
check("single ticket: nine hand-derived tier counts", all(r["tier_pairs"][k] == 28 * v for k, v in HAND.items()))
sets = {}
sets["30 random tickets, 3 slips of 10"] = [(i // 10 + 1, sorted(rng.sample(range(1, 36), 7))) for i in range(30)]
sets["30 random tickets, 30 slips"] = [(i + 1, t) for i, (_, t) in enumerate(sets["30 random tickets, 3 slips of 10"])]
base = sorted(rng.sample(range(1, 36), 10))
clump = [(i % 7 + 1, sorted(rng.sample(base, 7))) for i in range(30)]
sets["30 clumped tickets from 10 numbers (with repeats), 7 slips"] = clump
for name, rows in sets.items():
    fn = f"{TMP}/t_set.txt"; write(rows, fn)
    t0 = time.time(); a = c(fn); t1 = time.time(); b = verify.run(fn); t2 = time.time()
    single = [comb(7, k) * comb(28, 7 - k) for k in range(8)]
    check(name + ": pairs with exactly k hits = 30 x single", a["hits_pairs"] == [30 * s for s in single])
    check(name + ": tier pair counts = 30 x single", all(a["tier_pairs"][k] == 28 * 30 * v for k, v in HAND.items()))
    same = all(a[k] == b[k] for k in b)
    check(f"{name}: C = Python on every integer (C {t1-t0:.1f}s, Python {t2-t1:.1f}s)", same)
    if not same: print({k: (a[k], b[k]) for k in b if a[k] != b[k]})
    print("   any prize", a["ev_any"], ">=5", a["ev_ge5"], ">=6", a["ev_ge6"], "mean losing slips", sum(i * v for i, v in enumerate(a["losing_slips_hist"])) / a["outcomes"])
print("ALL PASS" if ok else "SOMETHING FAILED"); sys.exit(0 if ok else 1)
