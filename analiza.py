import sys, csv, math, statistics, hashlib, hmac
from collections import Counter, defaultdict

path = sys.argv[1]
rows=[]
with open(path, encoding='utf-8-sig') as f:
    r=csv.reader(f, delimiter=';')
    header=next(r)
    for line in r:
        if len(line)<16 or line[5]=='' or not line[5].strip():
            rows.append(None); continue
        try:
            nums=sorted(int(line[i]) for i in range(5,16))
        except ValueError:
            rows.append(None); continue
        rows.append({'rb':line[0],'god':line[1],'kolo':line[2],'dat':line[3],'nums':nums})

full=[x for x in rows if x]
empties=[i for i,x in enumerate(rows) if x is None]
N=len(full)
print(f"redaka ukupno: {len(rows)}   potpunih kola: {N}   praznih: {len(empties)}")
for i in empties:
    # show the raw row context
    print("  prazan redak na indeksu", i+2, "(datum iz susjeda:", rows[i-1]['dat'] if i>0 and rows[i-1] else '?', '->', rows[i+1]['dat'] if i+1<len(rows) and rows[i+1] else '?', ')')
print("prvo kolo:", full[0]['dat'], full[0]['kolo'], "  zadnje:", full[-1]['dat'], full[-1]['kolo'])

# all draws as frozensets
draws=[frozenset(x['nums']) for x in full]

# 1) frequency + chi-square
cnt=Counter()
for d in draws:
    cnt.update(d)
exp=N*11/22  # = N/2
chi=sum((cnt[n]-exp)**2/exp for n in range(1,23))
sd=math.sqrt(N*0.5*0.5)
print(f"\n== Frekvencije ==  očekivano {exp:.1f} po broju, sd {sd:.2f}")
worst=sorted(range(1,23), key=lambda n: abs(cnt[n]-exp), reverse=True)[:4]
for n in range(1,23):
    print(f"  {n:2d}: {cnt[n]:4d}  ({(cnt[n]-exp)/sd:+.2f} sd)")
# chi-square p-value, df=21
def chi_sf(x,k):
    # survival of chi-square via regularized upper incomplete gamma, series
    import math
    if x<=0: return 1.0
    # use Wilson-Hilferty approx fallback is crude; do numerical integration
    # gamma(k/2) ; integrate t^(k/2-1)e^-t from x/2 to inf via upper incomplete
    a=k/2.0; xx=x/2.0
    # continued fraction for upper incomplete gamma Q(a,xx)
    # Lentz
    tiny=1e-300
    if xx< a+1:
        # series for lower P then Q=1-P
        ap=a; summ=1.0/a; term=summ
        for _ in range(10000):
            ap+=1; term*=xx/ap; summ+=term
            if abs(term)<abs(summ)*1e-15: break
        P=summ*math.exp(-xx+a*math.log(xx)-math.lgamma(a))
        return 1-P
    else:
        b=xx+1-a; c=1/tiny; d=1/b; h=d
        for i in range(1,10000):
            an=-i*(i-a); b+=2
            d=an*d+b
            if abs(d)<tiny: d=tiny
            c=b+an/c
            if abs(c)<tiny: c=tiny
            d=1/d; dele=d*c; h*=dele
            if abs(dele-1)<1e-15: break
        Q=math.exp(-xx+a*math.log(xx)-math.lgamma(a))*h
        return Q
print(f"  hi-kvadrat {chi:.2f}, df=21, p={chi_sf(chi,21):.3f}")

# 2) runs test per number (sequence of in/out over kola), aggregate
import random
total_runs=0; exp_runs=0; var_runs=0
z_list=[]
for n in range(1,23):
    seq=[1 if n in d else 0 for d in draws]
    n1=sum(seq); n0=len(seq)-n1
    runs=1+sum(1 for i in range(1,len(seq)) if seq[i]!=seq[i-1])
    if n1>0 and n0>0:
        er=1+2*n1*n0/(n1+n0)
        vr=2*n1*n0*(2*n1*n0-n1-n0)/((n1+n0)**2*(n1+n0-1))
        z=(runs-er)/math.sqrt(vr)
        z_list.append(z)
print(f"\n== Runs test (po broju, prosjek z) == {statistics.mean(z_list):+.3f}  (očekivano ~0, |z|>1.96 bi bila sumnja); max |z| = {max(abs(z) for z in z_list):.2f}")

# 3) autocorrelation lags 1..7 (overlap of draw t with draw t-lag)
print("\n== Preklapanje izvlačenja na razmaku L (teorija 5.50) ==")
for L in range(1,8):
    ov=[len(draws[i]&draws[i-L]) for i in range(L,len(draws))]
    print(f"  L={L}: prosjek {statistics.mean(ov):.3f}  sd {statistics.pstdev(ov):.3f}")

# 4) gap test: distribution of gaps between consecutive appearances of a number; geometric(0.5) expected
gaps=[]
for n in range(1,23):
    last=None
    for i,d in enumerate(draws):
        if n in d:
            if last is not None: gaps.append(i-last)
            last=i
gc=Counter(gaps)
print("\n== Gap test (razmak između pojava broja), očekivano geometrijski p=0.5 ==")
tot=len(gaps)
chi_gap=0; dfg=0
for g in range(1,8):
    obs=gc[g]; e=tot*0.5**g
    chi_gap+=(obs-e)**2/e; dfg+=1
    print(f"  razmak {g}: opaženo {obs:5d}  očekivano {e:7.1f}")
tail=sum(v for k,v in gc.items() if k>=8); et=tot*0.5**7
chi_gap+=(tail-et)**2/et
print(f"  razmak 8+: opaženo {tail:5d}  očekivano {et:7.1f}")
print(f"  hi-kvadrat gap {chi_gap:.2f}, df={dfg}, p={chi_sf(chi_gap,dfg):.3f}")

# 5) sum distribution
sums=[sum(x['nums']) for x in full]
print(f"\n== Zbroj 11 brojeva == prosjek {statistics.mean(sums):.2f} (teorija 126.5), sd {statistics.pstdev(sums):.2f}, raspon {min(sums)}-{max(sums)}")

# 6) exact repeats and complements
seen={}
for i,d in enumerate(draws):
    key=tuple(sorted(d))
    if key in seen:
        print(f"\n== Ponovljeno izvlačenje == {full[seen[key]]['dat']} (kolo {full[seen[key]]['kolo']}) == {full[i]['dat']} (kolo {full[i]['kolo']}): {sorted(d)}  razmak {i-seen[key]} kola")
    seen[key]=i
# complement check
compl=0
allset=set(range(1,23))
seenset=set(tuple(sorted(d)) for d in draws)
for d in draws:
    c=tuple(sorted(allset-set(d)))
    if c in seenset: compl+=1
print(f"komplementarnih parova (pojava): {compl}")

# 7) pair frequencies extreme
pc=Counter()
for d in draws:
    ds=sorted(d)
    for a in range(len(ds)):
        for b in range(a+1,len(ds)):
            pc[(ds[a],ds[b])]+=1
pe=N* (11*10)/(22*21)  # expected pair count
pvals=[(p,c) for p,c in pc.items()]
pmax=max(pvals,key=lambda t:t[1]); pmin=min(pvals,key=lambda t:t[1])
psd=math.sqrt(pe*(1-(11*10)/(22*21)))
print(f"\n== Parovi == očekivano {pe:.1f} po paru (sd≈{psd:.2f}); najčešći {pmax[0]}={pmax[1]} ({(pmax[1]-pe)/psd:+.2f}sd), najrjeđi {pmin[0]}={pmin[1]} ({(pmin[1]-pe)/psd:+.2f}sd)")

# 8) day-of-week dependence (does weekday change frequencies?) quick chi over parity by weekday
print("\n== Zadnje kolo u datoteci ==", full[-1]['dat'], "kolo", full[-1]['kolo'])
