#!/usr/bin/env python3
"""Polite, restartable downloader of the month lists of the older 7/39 game and of Loto 6/45 (replication data for the serial test)."""
import os, sys, time, subprocess
CACHE=sys.argv[1]; os.makedirs(CACHE,exist_ok=True); UA="Mozilla/5.0 (compatible; research)"
def curl(url,out,ym):
    r=subprocess.run(["curl","-sS","-L","-m","60","-A",UA,"-o",out+".part","-w","%{http_code}",url,"--data-urlencode","mode=month","--data-urlencode",f"year_month={ym}"],capture_output=True,text=True)
    if r.stdout.strip()=="200": os.replace(out+".part",out)
    return r.stdout.strip(),r.stderr.strip()
jobs=[]
for game,url,y0,y1 in (("l7","https://www.lotteryextreme.com/croatia/loto7-results",(2006,1),(2018,9)),("l6","https://www.lotteryextreme.com/croatia/loto6od45-results",(2010,1),(2026,12))):
    y,m=y0
    while (y,m)<=y1: jobs.append((game,url,f"{y}-{m:02d}")); y,m=(y,m+1) if m<12 else (y+1,1)
bad=0
for g,u,ym in jobs:
    o=f"{CACHE}/{g}_{ym}.html"
    if os.path.exists(o): continue
    c,e=curl(u,o,ym); print(g,ym,c,e,flush=True); bad=bad+1 if c!="200" else 0
    if bad>=5: print("five failures in a row, stopping"); break
    time.sleep(1.2)
print("done")
