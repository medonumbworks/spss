#!/usr/bin/env python3
"""Parse cached per-draw winners pages into data/winners.csv."""
import sys, re, glob, csv
CACHE, OUT = sys.argv[1], sys.argv[2]
TIERS = ["7","6+1","6","5+1","5","4+1","4","3+1","0+1"]
def num(s): return float(s.replace(".","").replace(",",".").strip())
rows = []
for fn in sorted(glob.glob(f"{CACHE}/draw_*.html")):
    t = open(fn, encoding="utf-8", errors="replace").read()
    d = re.search(r"draw_(\d{4}-\d\d-\d\d)", fn)[1]
    h = re.search(r"\((\d+)\)<BR><BR><ul class='displayball'[^>]*>(.*?)</ul>", t, re.S)
    rnd = int(h[1]) if h else None
    nums = [int(x) for x in re.findall(r"<li>\s*(\d+)", h[2])] if h else []
    w, p, cur = {}, {}, set()
    for m in re.finditer(r"Match ([0-9+]+)<td>\s*([0-9.]+)(?:&nbsp;|\s)*<td>\s*([0-9.,]+)\s*(&euro;|kn|HRK|[A-Za-z&;]*)", t):
        w[m[1]] = int(m[2].replace(".","")); p[m[1]] = num(m[3]); cur.add(m[4])
    tw = re.search(r"Total Winners:&nbsp;<td[^>]*>\s*([0-9.]+)", t)
    tp = re.search(r"Total payout:&nbsp;<td[^>]*>\s*([0-9.,]+)\s*(&euro;|kn|HRK)?", t)
    rows.append([d, rnd, " ".join(map(str, nums)), "/".join(sorted(cur))] + [w.get(k) for k in TIERS] + [p.get(k) for k in TIERS] +
                [int(tw[1].replace(".","")) if tw else None, tp[1] if tp else None])
with open(OUT, "w", newline="") as f:
    c = csv.writer(f)
    c.writerow(["date","round","numbers","cur"] + ["w"+k for k in TIERS] + ["p"+k for k in TIERS] + ["total_winners","total_payout"])
    c.writerows(rows)
print("parsed", len(rows), rows[0][0] if rows else None, rows[-1][0] if rows else None)
print("incomplete", [r[0] for r in rows if any(x is None for x in r[4:22])])
