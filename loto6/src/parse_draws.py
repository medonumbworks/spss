#!/usr/bin/env python3
"""Parse cached winners pages into data/winners.csv (date, round, numbers, bonus, winners and payout per tier, totals)."""
import re,sys,glob,csv
T=["6","5+1","5","4","3"]; num=lambda s: float(s.replace('.','').replace(',','.')); rows=[]
for f in sorted(glob.glob(sys.argv[1]+"/draw_*.html")):
    s=open(f,encoding='utf-8',errors='replace').read(); d=re.search(r'draw_(\d{4}-\d\d-\d\d)',f)[1]
    h=re.search(r"20\d\d \((\d+)\)(.*?)</ul>",s,re.S)
    n=[int(x) for x in re.findall(r"<li[^>]*>\s*(\d+)",h[2])] if h else []
    w,p,cur={},{},set()
    for m in re.finditer(r"Match ([0-9+]+)<td>\s*([0-9.]+)(?:&nbsp;|\s)*<td>\s*([0-9.,]+)\s*(&euro;|kn|HRK|[A-Za-z&;]*)",s): w[m[1]]=int(m[2].replace('.','')); p[m[1]]=num(m[3]); cur.add(m[4])
    tw=re.search(r"Total Winners:&nbsp;<td[^>]*>\s*([0-9.]+)",s); tp=re.search(r"Total payout:&nbsp;<td[^>]*>\s*([0-9.,]+)",s)
    rows.append([d,h and int(h[1])]+n+["/".join(sorted(cur))]+[w.get(k) for k in T]+[p.get(k) for k in T]+[tw and num(tw[1]),tp and num(tp[1])])
c=csv.writer(open(sys.argv[2],'w')); c.writerow("date,round,n1,n2,n3,n4,n5,n6,bonus,cur".split(',')+["w"+k for k in T]+["p"+k for k in T]+["total_winners","total_payout"])
bad=[r[0] for r in rows if len(r)!=22 or None in r]; c.writerows([r for r in rows if len(r)==22]); print("parsed",len(rows),rows[0][0],rows[-1][0],"incomplete",bad)
