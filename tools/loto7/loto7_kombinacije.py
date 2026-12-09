#!/usr/bin/env python3
"""Loto 7 (7 od 35): 10 jednostavnih kombinacija s najvećim pokrivanjem.

Nijedna metoda ne mijenja vjerojatnost da *jedna* kombinacija pogodi: svaka od
C(35,7) = 6.724.520 kombinacija ima istu šansu, a izvlačenja su nezavisna
(vruće/hladne brojke ništa ne predviđaju; vidi χ² test u ispisu).
Matematički opravdano je samo dvoje:

1. Pokrivanje (dizajn): 10 x 7 = 70 mjesta = 35 brojeva x 2. Kombinacije su
   vrhovi grafa K10 bez 2-faktora (7-regularan graf s 35 bridova), a brojevi
   su bridovi. Zato se svaki broj od 1 do 35 pojavljuje točno dvaput, a bilo
   koje dvije kombinacije dijele najviše jedan broj. Očekivani broj dobitnih
   kombinacija isti je za svaki izbor, ali ovakvo raspršenje diže vjerojatnost
   da je *barem jedna* kombinacija dobitna.
2. Filtar protiv popularnih uzoraka (rođendani, nizovi, linije na listiću,
   aritmetički nizovi, nedavna izvlačenja): ne mijenja šansu za pogodak, ali
   ako se pogodi, dobitak se dijeli s manje ljudi.

Dobitni razredi (Hrvatska lutrija): 7, 6+1, 6, 5+1, 5, 4+1, 4, 3+1, 0+1
(+1 = dopunski broj, izvlači se iz preostalih 28 brojeva).

Skripta bira najbolji dizajn točnim prolazom kroz svih 6.724.520 izvlačenja
(i sve dopunske brojeve), raspoređuje brojeve po bridovima simuliranim
kaljenjem i uspoređuje rezultat s 10 nasumičnih (quick-pick) kombinacija.
"""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

N, K, T = 35, 7, 10
TOTAL = math.comb(N, K)
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- dizajn
def design_edges(cycles):
    """K10 bez 2-faktora sastavljenog od ciklusa zadanih duljina (zbroj 10)."""
    removed, start = set(), 0
    for L in cycles:
        for i in range(L):
            removed.add(frozenset((start + i, start + (i + 1) % L)))
        start += L
    assert start == T
    edges = [(i, j) for i in range(T) for j in range(i + 1, T)
             if frozenset((i, j)) not in removed]
    inc = [[k for k, (a, b) in enumerate(edges) if v in (a, b)] for v in range(T)]
    assert len(edges) == N and all(len(x) == K for x in inc)
    return edges, inc


def tickets_from(assign, inc):
    return [sorted(assign[k] for k in inc[v]) for v in range(T)]


# ---------------------------------------------------- filtar (tvrda pravila)
def has_ap(c, length=4):
    s = set(c)
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            d = c[j] - c[i]
            if all(c[i] + m * d in s for m in range(2, length)):
                return True
    return False


def hard_violations(c, recent2, recent20):
    v = 0
    v += sum(x % 2 for x in c) not in (3, 4)            # par/nepar 3:4 ili 4:3
    v += sum(x <= 17 for x in c) not in (3, 4)          # nisko/visoko 3:4 ili 4:3
    v += not 106 <= sum(c) <= 146                       # zbroj oko sredine (126)
    v += max(0, sum(c[i + 1] - c[i] == 1 for i in range(K - 1)) - 1)  # najviše 1 par susjednih
    v += any(c[i + 2] - c[i] == 2 for i in range(K - 2))              # nikad 3 zaredom
    for key in (lambda x: x % 10,          # ista zadnja znamenka
                lambda x: (x - 1) // 7,    # red listića širine 7
                lambda x: (x - 1) % 7,     # stupac listića širine 7
                lambda x: (x - 1) // 5,    # red listića širine 5
                lambda x: (x - 1) % 5):    # stupac listića širine 5
        v += sum(max(0, n - 2) for n in Counter(map(key, c)).values())
    dec = Counter(min(x // 10, 3) for x in c)           # 1-9, 10-19, 20-29, 30-35
    v += sum(max(0, n - 3) for n in dec.values()) + (len(dec) < 3)
    v += has_ap(c, 4)                                   # nema aritm. niza od 4
    v += max(0, sum(x <= 12 for x in c) - 3)            # najviše 3 "mjeseca"
    for d in recent2:                                   # najviše 2 iz zadnja 2 kola
        v += max(0, len(set(c) & d) - 2)
    for d in recent20:                                  # najviše 3 iz zadnjih 20 kola
        v += max(0, len(set(c) & d) - 3)
    return v


def soft_cost(c):
    # Rođendanski igrači biraju samo 1-31 (1-12 i kao mjesec). 32-35 ima 8 mjesta,
    # pa ih rasporedi po jedan u 8 kombinacija; brojeve 1-12 rasporedi ravnomjerno.
    big = sum(x >= 32 for x in c)
    months = sum(x <= 12 for x in c)
    high = sum(x >= 25 for x in c)
    return (40 * (big == 0) + 15 * max(0, big - 1) + 2 * months * months
            + 3 * max(0, 3 - high) ** 2)


def anneal(rng, edges, inc, recent2, recent20, iters=60000):
    def cost(v, assign):
        c = sorted(assign[k] for k in inc[v])
        return 1000 * hard_violations(c, recent2, recent20) + soft_cost(c)

    assign = list(range(1, N + 1))
    rng.shuffle(assign)
    costs = [cost(v, assign) for v in range(T)]
    cur = sum(costs)
    best, best_assign = cur, assign[:]
    for it in range(iters):
        temp = 40.0 * (1 - it / iters) + 0.05
        k1, k2 = rng.sample(range(N), 2)
        aff = set(edges[k1]) | set(edges[k2])
        assign[k1], assign[k2] = assign[k2], assign[k1]
        new = {v: cost(v, assign) for v in aff}
        delta = sum(new[v] - costs[v] for v in aff)
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            for v in aff:
                costs[v] = new[v]
            cur += delta
            if cur < best:
                best, best_assign = cur, assign[:]
        else:
            assign[k1], assign[k2] = assign[k2], assign[k1]
    return best, best_assign


# ------------------------------------------- točna procjena (sva izvlačenja)
def all_draw_masks():
    """Bitmaske svih C(35,7) izvlačenja (bit x-1 = broj x)."""
    layers = [np.zeros(1, dtype=np.uint64)] + [np.zeros(0, dtype=np.uint64)] * K
    for n in range(N):
        bit = np.uint64(1 << n)
        layers = [layers[0]] + [np.concatenate([layers[k], layers[k - 1] | bit])
                                for k in range(1, K + 1)]
    out = layers[K]
    assert len(out) == TOTAL
    return out


def mask(c):
    return np.uint64(sum(1 << (x - 1) for x in c))


def evaluate(tix, draws):
    """Točne vjerojatnosti preko svih izvlačenja i svih 28 mogućih dopunskih."""
    zero = np.uint64(0)
    best = np.zeros(len(draws), dtype=np.uint8)
    u3 = np.zeros(len(draws), dtype=np.uint64)     # nepogođeni brojevi kombinacija s 3 pogotka
    u03 = np.zeros(len(draws), dtype=np.uint64)    # ... s 0 ili 3 pogotka
    for c in tix:
        m = mask(c)
        hits = np.bitwise_count(draws & m).astype(np.uint8)
        best = np.maximum(best, hits)
        miss = ~draws & m
        u3 |= np.where(hits == 3, miss, zero)
        u03 |= np.where((hits == 3) | (hits == 0), miss, zero)
    ge4 = float(np.count_nonzero(best >= 4))
    below = best < 4
    d3 = float(np.sum(np.bitwise_count(u3[below]), dtype=np.float64)) / 28
    d03 = float(np.sum(np.bitwise_count(u03[below]), dtype=np.float64)) / 28
    return {
        "bilo koji dobitak (i 0+1)": (ge4 + d03) / TOTAL,
        "3+1 ili bolje": (ge4 + d3) / TOTAL,
        "4 ili bolje": ge4 / TOTAL,
        "5 ili bolje": float(np.count_nonzero(best >= 5)) / TOTAL,
        "6 ili bolje": float(np.count_nonzero(best >= 6)) / TOTAL,
        "7 (jackpot)": float(np.count_nonzero(best >= 7)) / TOTAL,
    }


def single_ticket_tiers():
    """Vjerojatnosti razreda za jednu kombinaciju (dopunski iz preostalih 28)."""
    p = {}
    for m in range(K + 1):
        pm = math.comb(K, m) * math.comb(N - K, K - m) / TOTAL
        p[(m, 1)] = pm * (K - m) / 28
        p[(m, 0)] = pm * (1 - (K - m) / 28)
    return p


def random_set(rng):
    return [sorted(rng.sample(range(1, N + 1), K)) for _ in range(T)]


# ------------------------------------------------------- χ² test učestalosti
def chi2_sf_even(x, df):
    """P(χ²_df > x) za paran df (zatvoreni oblik)."""
    m, h = df // 2, x / 2
    term, s = 1.0, 1.0
    for j in range(1, m):
        term *= h / j
        s += term
    return math.exp(-h) * s


def frequency_test(freq, rng, sims=20000):
    obs = np.array([freq[str(i)] for i in range(1, N + 1)], dtype=float)
    total = obs.sum()
    n = total / K                       # broj izvlačenja
    p = K / N
    # izvlačenje bez vraćanja: kov. matrica = n p (1-p) N/(N-1) (I - J/N)  -> χ²(N-1)
    stat = float(((obs - n * p) ** 2).sum() / (n * p * (1 - p) * N / (N - 1)))
    pval = chi2_sf_even(stat, N - 1)
    # Monte Carlo: koliko je često najčešći broj barem ovoliko čest čistim slučajem
    nd = int(round(n))
    hits = 0
    gen = np.random.default_rng(rng.randrange(2**32))
    for _ in range(sims // 100):
        draws = np.argsort(gen.random((100, nd, N)), axis=2)[:, :, :K]
        counts = np.stack([np.bincount(d.ravel(), minlength=N) for d in draws])
        hits += int(np.count_nonzero(counts.max(axis=1) >= obs.max()))
    return stat, pval, int(obs.argmax()) + 1, int(obs.max()), n * p, hits / (sims // 100 * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--restarts", type=int, default=12)
    ap.add_argument("--baseline", type=int, default=60,
                    help="broj nasumičnih skupova za usporedbu")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    data = json.loads((HERE / "podaci.json").read_text(encoding="utf-8"))
    recent = [set(d["brojevi"]) for d in data["zadnja_izvlacenja"]]
    recent2, recent20 = recent[:2], recent[:20]

    draws = all_draw_masks()

    # 1) koji 2-faktor ukloniti iz K10 (vjerojatnosti ne ovise o rasporedu brojeva)
    variants = {}
    for cyc in ([10], [5, 5], [4, 6], [3, 7], [3, 3, 4]):
        edges, inc = design_edges(cyc)
        variants[tuple(cyc)] = evaluate(tickets_from(list(range(1, N + 1)), inc), draws)
    key = lambda c: (variants[c]["3+1 ili bolje"], variants[c]["bilo koji dobitak (i 0+1)"])
    best_cyc = max(variants, key=key)
    print("Dizajn K10 bez ciklusa:")
    for c, r in variants.items():
        print(f"  {str(list(c)):<11} P(3+1 ili bolje)={r['3+1 ili bolje']:.5%}  "
              f"P(bilo koji)={r['bilo koji dobitak (i 0+1)']:.5%}  P(4+)={r['4 ili bolje']:.5%}"
              + ("   <- odabran" if c == best_cyc else ""))
    edges, inc = design_edges(list(best_cyc))

    # 2) raspored brojeva (filtar protiv popularnih uzoraka)
    runs = [anneal(rng, edges, inc, recent2, recent20) for _ in range(args.restarts)]
    energy, assign = min(runs, key=lambda r: r[0])
    tix = sorted(tickets_from(assign, inc))
    hv = sum(hard_violations(c, recent2, recent20) for c in tix)
    cnt = Counter(x for c in tix for x in c)
    assert sorted(cnt) == list(range(1, N + 1)) and set(cnt.values()) == {2}
    ov = Counter(len(set(a) & set(b)) for i, a in enumerate(tix) for b in tix[i + 1:])
    print(f"\nseed={args.seed} energija={energy} prekršaja filtra={hv} | "
          f"svaki broj 1-35 točno 2x | presjeci parova kombinacija: {dict(ov)}")
    for i, c in enumerate(tix, 1):
        print(f"{i:2d}: " + " ".join(f"{x:2d}" for x in c)
              + f"   zbroj={sum(c)} nepar={sum(x % 2 for x in c)} nisko(1-17)={sum(x <= 17 for x in c)}"
              + f" max iz zadnjih 20 kola={max(len(set(c) & d) for d in recent20)}")

    # 3) točne vjerojatnosti i usporedba s nasumičnim kombinacijama
    r = evaluate(tix, draws)
    base = [evaluate(random_set(rng), draws) for _ in range(args.baseline)]
    print(f"\nP(barem jedna od 10 kombinacija)   ovaj skup   10 nasumičnih (prosjek {args.baseline})")
    for k in r:
        b = sum(x[k] for x in base) / len(base)
        print(f"  {k:<28} {r[k]:>10.4%} {b:>14.4%}")

    # 4) očekivani povrat po 1 € (isplate iz kola 97, bez jackpota i 6+1)
    pt = single_ticket_tiers()
    pay = data["isplata_kolo_97_eur"]
    ev = sum(pt[(m, d)] * pay[f"{m}+1" if d else str(m)]
             for (m, d) in pt if (f"{m}+1" if d else str(m)) in pay
             and (f"{m}+1" if d else str(m)) not in ("7", "6+1"))
    p_any = sum(pt[(m, 1)] for m in (0, 3, 4, 5, 6)) + sum(pt[(m, 0)] for m in (4, 5, 6, 7))
    print(f"\nJedna kombinacija: P(dobitak) = 1:{1 / p_any:.1f}, P(jackpot) = 1:{TOTAL:,}")
    print(f"Očekivani povrat po 1 € bez jackpota i 6+1 (isplate kola 97): {ev:.3f} €"
          f"; jackpot od 1 mil. € dodaje {1e6 / TOTAL:.3f} €")

    # 5) imaju li 'vrući' brojevi ikakvu značajnost?
    f = data["ucestalost_500_izvlacenja"]
    stat, pval, top, topn, exp, pmax = frequency_test(f["broj"], rng)
    print(f"\nχ² test jednolikosti ({f['razdoblje']}, ~{round(sum(f['broj'].values()) / K)} kola): "
          f"χ²={stat:.2f}, df=34, p={pval:.3f}")
    print(f"Najčešći broj {top} ({topn}x, očekivano {exp:.1f}x): "
          f"čistim slučajem se toliko čest broj pojavi u {pmax:.0%} slučajeva")


if __name__ == "__main__":
    main()
