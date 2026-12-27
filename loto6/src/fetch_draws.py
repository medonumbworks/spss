#!/usr/bin/env python3
"""Polite, restartable downloader of the per-draw winners pages of Loto 6/45. usage: fetch_draws.py cache dates.txt"""
import os,sys,time,subprocess
C=sys.argv[1]; os.makedirs(C,exist_ok=True); gone=0
for d in [l.strip() for l in open(sys.argv[2]) if l.strip()]:
    o=f"{C}/draw_{d}.html"
    if os.path.exists(o): continue
    r=subprocess.run(["curl","-sS","-g","-L","-m","60","-A","Mozilla/5.0 (compatible; research)","-o",o+".part","-w","%{http_code}",f"https://www.lotteryextreme.com/croatia/loto6-rezultati({d})"],capture_output=True,text=True)
    c=r.stdout.strip(); print(d,c,r.stderr.strip(),flush=True)
    if c=="200": os.replace(o+".part",o)
    gone=gone+1 if c!="200" else 0
    if gone>=12: print("12 failures in a row, stopping"); break
    time.sleep(1.2)
print("done")
