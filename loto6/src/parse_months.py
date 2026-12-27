#!/usr/bin/env python3
"""Parse cached month pages of Loto 6/45 (LotteryExtreme) into data/draws.csv: date, round, n1..n6, bonus, joker."""
import re,sys,glob,html,csv
rows={}
for f in sorted(glob.glob(sys.argv[1])):
    s=open(f,encoding='utf-8',errors='replace').read()
    t=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',re.sub(r'(?s)<script.*?</script>|<style.*?</style>',' ',s))))
    for m in re.finditer(r'(\d\d)\.(\d\d)\.(\d{4})[^()]{0,20}\((\d+)\)(?: Winners)?((?: \d{1,2}){7})(?: Joker: (\d+))?',t):
        n=list(map(int,m[5].split())); rows[f"{m[3]}-{m[2]}-{m[1]}"]=[int(m[4])]+n+[m[6] or '']
w=csv.writer(open(sys.argv[2],'w')); w.writerow("date,round,n1,n2,n3,n4,n5,n6,bonus,joker".split(','))
bad=0
for d in sorted(rows):
    r=rows[d]; n=r[1:7]
    if len(set(r[1:8]))!=7 or min(r[1:8])<1 or max(r[1:8])>45 or n!=sorted(n): bad+=1; print('check',d,r)
    w.writerow([d]+r)
print(len(rows),min(rows),max(rows),'irregular',bad)
