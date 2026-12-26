#!/usr/bin/env python3
"""Parse cached month pages into data/draws.csv (date, round, 7 numbers, bonus)."""
import sys, re, glob, csv, datetime
CACHE, OUT = sys.argv[1], sys.argv[2]
rows = {}
for fn in sorted(glob.glob(f"{CACHE}/month_*.html")):
    t = open(fn, encoding="utf-8", errors="replace").read()
    for m in re.finditer(r"Loto 7\s*&nbsp;\s*(\d\d)\.(\d\d)\.(\d{4})\s*\((\d+)\).*?<ul class='displayball'[^>]*>(.*?)</ul>", t, re.S):
        d = f"{m[3]}-{m[2]}-{m[1]}"
        nums = [int(x) for x in re.findall(r"<li>\s*(\d+)", m[5])]
        rows.setdefault(d, set()).add((int(m[4]), tuple(nums)))
with open(OUT, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["date", "round", "n1","n2","n3","n4","n5","n6","n7","bonus"])
    for d in sorted(rows):
        for r, nums in sorted(rows[d]):
            w.writerow([d, r, *nums])
print("draw rows", sum(len(v) for v in rows.values()), "dates", len(rows), "dates with >1 row", [d for d in rows if len(rows[d]) > 1])
