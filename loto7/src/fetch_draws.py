#!/usr/bin/env python3
"""Polite, restartable downloader for LotteryExtreme Loto 7 pages.
Month lists (all draws since 2018-10) and per-draw winners pages. Raw HTML is cached so a rerun only fetches what is missing.
"""
import os, sys, time, subprocess, datetime
CACHE = sys.argv[1]
MODE = sys.argv[2]           # months | draws
UA = "Mozilla/5.0 (compatible; research)"
os.makedirs(CACHE, exist_ok=True)
def curl(url, out, data=None):
    cmd = ["curl", "-sS", "-L", "-m", "60", "-A", UA, "-o", out + ".part", "-w", "%{http_code}", url]
    if data:
        for k, v in data.items():
            cmd += ["--data-urlencode", f"{k}={v}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    code = r.stdout.strip()
    if code == "200":
        os.replace(out + ".part", out)
    return code, r.stderr.strip()
if MODE == "months":
    y, m = 2018, 9
    while (y, m) <= (2026, 12):
        ym = f"{y}-{m:02d}"
        out = f"{CACHE}/month_{ym}.html"
        if not os.path.exists(out):
            code, err = curl("https://www.lotteryextreme.com/croatia/loto7-results", out, {"mode": "month", "year_month": ym})
            print(ym, code, err, flush=True)
            time.sleep(1.2)
        m += 1
        if m == 13: y, m = y + 1, 1
else:
    dates = [l.strip() for l in open(sys.argv[3]) if l.strip()]
    gone = 0
    for d in dates:                       # newest first
        out = f"{CACHE}/draw_{d}.html"
        if os.path.exists(out): continue
        code, err = curl(f"https://www.lotteryextreme.com/croatia/loto7-rezultati({d})", out)
        print(d, code, err, flush=True)
        gone = gone + 1 if code == "410" else 0
        if gone >= 12:
            print("12 consecutive 410 answers, stopping"); break
        time.sleep(1.2)
