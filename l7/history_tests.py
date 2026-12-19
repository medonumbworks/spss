#!/usr/bin/env python3
"""history_tests.py - ima li u proslim izvlacenjima (history.csv) iskoristivog odstupanja od postenog izvlacenja?

Pokretanje:  python3 history_tests.py [--dir D] [--sims 2000] [--n 122] [--out analiza.md]

Nulta hipoteza H0: svako izvlacenje je 7 od 35 bez ponavljanja, dopunski je jednako vjerojatan medu
preostalih 28, a izvlacenja su medusobno neovisna. Testovi:
  1. frekvencije glavnih brojeva, 2. frekvencije dopunskog broja, 3. frekvencije parova,
  4. ovisnost uzastopnih izvlacenja (broj zajednickih brojeva) - p-vrijednosti Monte Carlo simulacijom
     istog broja postenih izvlacenja (generator sa sjemenom iz secrets);
  5. test unaprijed (walk-forward): prije svakog izvlacenja od 101. nadalje odabere se 7 brojeva samo
     iz ranijih izvlacenja (vruci, vruci zadnjih 50, hladni, najdulje neizvuceni) i broje pogoci.
     Pod H0 pogoci su hipergeometrijski (ocekivanje tocno 1,4 po izvlacenju) bez obzira na pravilo.
Na kraju: najoptimisticniji scenarij koji povijest jos dopusta i gornja granica P(6+) za N kombinacija.
Sve je samo informativno; prosla izvlacenja ne predvidaju buduca.
"""
import argparse
import math
import random
import secrets
import sys
from fractions import Fraction
from pathlib import Path

import l7lib as L

NN, KK = L.NN, 7
NPAIR = NN * (NN - 1) // 2


def hyper_pmf():
    """Raspodjela pogodaka 7 odabranih brojeva u postenom izvlacenju 7 od 35 (tocno)."""
    tot = math.comb(NN, KK)
    return [Fraction(math.comb(KK, k) * math.comb(NN - KK, KK - k), tot) for k in range(KK + 1)]


def stats_of(draws):
    """draws: lista (lista 7 brojeva 0-34, dopunski 0-34). Vraca (X2 brojevi, X2 dopunski, X2 parovi,
    zbroj zajednickih brojeva uzastopnih izvlacenja)."""
    D = len(draws)
    cnt = [0] * NN
    bc = [0] * NN
    pc = [0] * (NN * NN)
    ov = 0
    prev = None
    for m, b in draws:
        for x in m:
            cnt[x] += 1
        bc[b] += 1
        ms = sorted(m)
        for i in range(KK):
            a = ms[i] * NN
            for j in range(i + 1, KK):
                pc[a + ms[j]] += 1
        if prev is not None:
            ov += len(prev.intersection(m))
        prev = set(m)
    e1 = D * KK / NN
    e2 = D / NN
    e3 = D * Fraction(KK * (KK - 1), NN * (NN - 1))
    e3 = float(e3)
    x1 = sum((c - e1) ** 2 for c in cnt) / e1
    x2 = sum((c - e2) ** 2 for c in bc) / e2
    x3 = sum((pc[i * NN + j] - e3) ** 2 for i in range(NN) for j in range(i + 1, NN)) / e3
    return x1, x2, x3, ov, cnt, bc


def simulate(D, sims, rng):
    pop = range(NN)
    out = []
    for _ in range(sims):
        dr = []
        for _ in range(D):
            s = rng.sample(pop, KK + 1)        # 8. element: jednako vjerojatan medu preostalih 28
            dr.append((s[:KK], s[KK]))
        out.append(stats_of(dr)[:4])
    return out


def walk_forward(draws, start=100, window=50):
    """Pogoci pravila koja biraju 7 brojeva samo iz ranijih izvlacenja."""
    rules = ["vruci (sva ranija)", "vruci (zadnjih %d)" % window, "hladni (sva ranija)", "najdulje neizvuceni"]
    res = {r: [0, 0, 0] for r in rules}     # zbroj pogodaka, izvlacenja s >= 4 pogotka, broj izvlacenja
    cnt = [0] * NN
    win = [0] * NN
    last = [-1] * NN
    for t, (m, _) in enumerate(draws):
        if t >= start:
            order = list(range(NN))
            picks = {
                rules[0]: sorted(order, key=lambda i: (-cnt[i], i))[:KK],
                rules[1]: sorted(order, key=lambda i: (-win[i], i))[:KK],
                rules[2]: sorted(order, key=lambda i: (cnt[i], i))[:KK],
                rules[3]: sorted(order, key=lambda i: (last[i], i))[:KK],
            }
            ms = set(m)
            for r, p in picks.items():
                h = len(ms.intersection(p))
                res[r][0] += h
                res[r][1] += h >= 4
                res[r][2] += 1
        for x in m:
            cnt[x] += 1
            win[x] += 1
            last[x] = t
        if t - window >= 0:
            for x in draws[t - window][0]:
                win[x] -= 1
    return res


def binom_upper(n, p, x):
    """P(X >= x) za X ~ Bin(n, p), tocno."""
    p = Fraction(p)
    return float(sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(x, n + 1)))


def weighted_hits(w):
    """Ponderirano izvlacenje bez ponavljanja (Walleniusov model): 7 brojeva listica ima tezinu w, ostalih 28
    tezinu 1. Vraca (vjerojatnost da je pojedini broj listica izvucen, P(>= 6 pogodaka))."""
    dist = {0: 1.0}
    for d in range(KK):
        nd = {}
        for h, p in dist.items():
            rt, ro = KK - h, (NN - KK) - (d - h)
            pt = rt * w / (rt * w + ro)
            nd[h + 1] = nd.get(h + 1, 0.0) + p * pt
            nd[h] = nd.get(h, 0.0) + p * (1 - pt)
        dist = nd
    mean = sum(h * p for h, p in dist.items())
    return mean / KK, dist.get(6, 0.0) + dist.get(7, 0.0)


def solve_w(target, key):
    """Najmanja tezina w >= 1 za koju je weighted_hits(w)[key] >= target (bisekcija)."""
    lo, hi = 1.0, 2.0
    while weighted_hits(hi)[key] < target:
        hi *= 2
        if hi > 1e9:
            return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if weighted_hits(mid)[key] < target:
            lo = mid
        else:
            hi = mid
    return hi


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def f2(x, d=2):
    return L._fmt_dec(Fraction(x).limit_denominator(10 ** 9), d)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Testovi postenosti i iskoristivosti proslih izvlacenja")
    ap.add_argument("--dir", default=str(L.PROJECT_DIR))
    ap.add_argument("--history", default=None)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--n", type=int, default=None, help="broj kombinacija za granicu P(6+); zadano N iz config.py")
    ap.add_argument("--out", default=None, help="zadano: DIR/analiza.md")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    hist = Path(a.history) if a.history else d / "history.csv"
    outp = Path(a.out) if a.out else d / "analiza.md"
    rows, skipped = L.load_history_rows(hist)
    rows.sort(key=lambda r: r[0])
    draws = [([x - 1 for x in L.from_mask(m)], b - 1) for _, m, b in rows]
    D = len(draws)
    if D < 120:
        print("Premalo izvlacenja za testove (%d)." % D)
        return 2
    n = a.n
    if n is None:
        cfg, missing = L.load_config(d / "config.py")
        n = cfg["N"] if cfg and not missing else 1

    x1, x2, x3, ov, cnt, bc = stats_of(draws)
    rng = random.Random(secrets.randbits(128))
    sims = simulate(D, a.sims, rng)
    eov = (D - 1) * Fraction(KK * KK, NN)
    pv = [
        (1 + sum(s[0] >= x1 for s in sims)) / (1 + len(sims)),
        (1 + sum(s[1] >= x2 for s in sims)) / (1 + len(sims)),
        (1 + sum(s[2] >= x3 for s in sims)) / (1 + len(sims)),
        (1 + sum(abs(s[3] - eov) >= abs(ov - eov) for s in sims)) / (1 + len(sims)),
    ]
    pmf = hyper_pmf()
    mu = sum(k * p for k, p in enumerate(pmf))
    var = sum(k * k * p for k, p in enumerate(pmf)) - mu * mu
    p4 = sum(pmf[4:])
    wf = walk_forward(draws)
    wf_rows = []
    for r, (hits, g4, T) in wf.items():
        z = (hits - T * mu) / math.sqrt(T * var)
        wf_rows.append((r, hits, T, z, math.erfc(abs(z) / math.sqrt(2)), g4, float(T * p4), binom_upper(T, p4, g4)))
    allp = pv + [w[4] for w in wf_rows]
    adj = holm(allp)

    e1 = D * KK / NN
    hi_i = max(range(NN), key=lambda i: cnt[i])
    lo_i = min(range(NN), key=lambda i: cnt[i])
    fair6 = Fraction(math.comb(7, 6) * math.comb(28, 1) + 1, math.comb(NN, KK))
    p_obs_max = cnt[hi_i] / D
    # krajnje optimisticno: svaki broj svake kombinacije izlazi koliko gornja granica 95 % za najcesci broj
    p_opt = p_obs_max + 1.96 * math.sqrt(p_obs_max * (1 - p_obs_max) / D)
    w_opt = solve_w(p_opt, 0)
    incl_opt, six_opt = weighted_hits(w_opt)
    need_ticket = 0.6 / n                                    # potrebno po kombinaciji za 60 % (granica unije)
    w_need = solve_w(need_ticket, 1)
    incl_need = weighted_hits(w_need)[0] if w_need else None

    o = ["# Ima li u prošlim izvlačenjima iskoristivog odstupanja?", ""]
    o.append("> Prošla izvlačenja ne predviđaju buduća. Ovo je provjera je li izvlačenje pošteno "
             "(ako nije, povijest bi to pokazala); ne utječe na izbor kombinacija.")
    o.append("")
    o.append("%d izvlačenja 7/35 + dopunski (%s – %s). H0: svako izvlačenje je slučajnih 7 od 35, dopunski "
             "slučajan među preostalih 28, izvlačenja neovisna. p-vrijednosti 1–4: Monte Carlo, %s simulacija "
             "po %d poštenih izvlačenja; 5: točna hipergeometrijska raspodjela (očekivano 1,4 pogotka)."
             % (D, rows[0][0], rows[-1][0], L.fmt_int(len(sims)), D))
    o.append("")
    o.append("| Test | Rezultat | p | p (Holm, %d testova) |" % len(allp))
    o.append("|---|---|---:|---:|")
    o.append("| 1. frekvencije brojeva | X² = %s; najčešći %d (%d×), najrjeđi %d (%d×), očekivano %s× | %s | %s |" % (
        f2(x1), hi_i + 1, cnt[hi_i], lo_i + 1, cnt[lo_i], f2(e1, 1), f2(pv[0], 3), f2(adj[0], 3)))
    o.append("| 2. frekvencije dopunskog | X² = %s; očekivano %s× po broju | %s | %s |" % (
        f2(x2), f2(D / NN, 1), f2(pv[1], 3), f2(adj[1], 3)))
    o.append("| 3. frekvencije parova (595) | X² = %s | %s | %s |" % (f2(x3), f2(pv[2], 3), f2(adj[2], 3)))
    o.append("| 4. uzastopna izvlačenja | %d zajedničkih brojeva, očekivano %s | %s | %s |" % (
        ov, f2(eov, 1), f2(pv[3], 3), f2(adj[3], 3)))
    for k, (r, hits, T, z, p, g4, e4, pg4) in enumerate(wf_rows):
        o.append("| 5. unaprijed: %s | %s pogotka po izvlačenju (z = %s); 4+ pogotka %d× (očekivano %s, "
                 "P(≥ %d) = %s) | %s | %s |" % (
                     r, f2(Fraction(hits, T), 3), f2(z), g4, f2(e4, 1), g4, f2(pg4, 3), f2(p, 3), f2(adj[4 + k], 3)))
    o.append("")
    sig = [i for i, q in enumerate(adj) if q < 0.05]
    if sig:
        o.append("**Nakon korekcije za višestruko testiranje značajno: %d test(ova).** To bi bio razlog za oprez, "
                 "ali ne i dokaz iskoristive prednosti: provjeriti na novim izvlačenjima." % len(sig))
    else:
        low = min(range(len(allp)), key=lambda i: allp[i])
        names = ["1", "2", "3", "4"] + ["5 (%s)" % w[0] for w in wf_rows]
        pre = (" Prije korekcije ispod 0,05 je samo test %s (p = %s); uz %d testova to se očekuje i slučajno "
               "(nakon korekcije p = %s)." % (names[low], f2(allp[low], 3), len(allp), f2(adj[low], 3))
               if allp[low] < 0.05 else "")
        o.append("**Nakon korekcije za višestruko testiranje nijedan test nije značajan: povijest ne pokazuje "
                 "odstupanje od poštenog izvlačenja, a pravila koja biraju brojeve iz povijesti nisu pogađala "
                 "više od slučaja.**" + pre)
    o.append("")
    o.append("Krajnje optimistično (više nego što povijest dopušta): kad bi svaki broj svake kombinacije izlazio "
             "u %s %% izvlačenja – gornja granica 95 %% za najčešći broj (%d: stvarno %s %%) – umjesto 20 %%, "
             "P(6+) po kombinaciji bila bi %s %% umjesto %s %%, a uz N = %d najviše %s %%."
             % (f2(p_opt * 100, 1), hi_i + 1, f2(p_obs_max * 100, 1), f2(six_opt * 100, 5),
                f2(float(fair6) * 100, 5), n, f2(min(1.0, n * six_opt) * 100, 3)))
    if incl_need is not None:
        o.append("Za 60 %% uz N = %d svaki broj na listiću morao bi izlaziti u %s %% izvlačenja; u povijesti "
                 "nijedan broj nije izlazio u više od %s %%." % (n, f2(incl_need * 100, 1), f2(p_obs_max * 100, 1)))
    o.append("Za pošteno izvlačenje granica je točna: P(6+) ≤ N × 197 / 6.724.520 za bilo koju metodu; za N = %d "
             "to je %s, a postiže se kad nikoje dvije kombinacije nemaju 5 ili više zajedničkih brojeva."
             % (n, L.fmt_pct(min(Fraction(1), n * fair6))))
    text = "\n".join(o) + "\n"
    outp.write_text(text, encoding="utf-8")
    print(text)
    print("Zapisano: %s" % outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
