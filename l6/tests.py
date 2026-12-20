#!/usr/bin/env python3
"""tests.py - svi testovi projekta l6.  Pokretanje: python3 tests.py   (izlazni kod 0 = sve proslo)

Pokriva: Fazu 1 (tocni brojevi jedne kombinacije, razredi, neovisna provjera evaluatora
Vennovim prebrojavanjem, vrijeme punog prolaza), cinjenice 1-4, Fazu 2 (pravila, i prema
played.txt), pocetni skup (pojas koristenja), SA (samoprovjera), leksikografski izbor,
ulaze (config/budzet/predlosci/prizes/played/history), xlsx, check.py, backtest i cijeli tok
l6.py s privremenom konfiguracijom u privremenom direktoriju, izbor.py (nabrajanje izvlacenja, pretraga
prema potpunom pretrazivanju, cijeli tok), doradu (sustav.c refine, K = 6), preimenovanje brojeva za
BEZ_SUSJEDNIH, konstrukcija.py i kandidati.txt te fetch_history.py (sinteticke stranice izvora).
Cijeli tok l6.py u testovima koristi L6_REFINE_STEPS = 20 (krace kaljenje u doradi); l6.py zadano 250.
"""
import os
import io
import re
import secrets
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction
from math import comb, prod
from pathlib import Path

import check
import l6
import l6lib as L

HERE = Path(__file__).resolve().parent
RESULTS = []
SUMMARY = []
RNG = secrets.SystemRandom()
KK, NN = L.KK, L.NN
SMALL_SAMPLE = 1 << 18          # manji uzorak samo za brze jedinicne testove SA (l6.py koristi L.SA_SAMPLE)


def ok(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print("%s %s%s" % ("OK  " if cond else "FAIL", name, (" - " + detail) if detail else ""), flush=True)
    return bool(cond)


# ----------------------------------------------------------------------------- neovisni evaluator
def class_of(k, plus):
    if k == 6:
        return "6"
    if k == 5:
        return "5+1" if plus else "5"
    if k in (4, 3):
        return str(k)
    return None


def venn_eval(tickets, amounts=None, stake=0, prag=0):
    """Tocno prebrojavanje bez nabrajanja izvlacenja: brojevi se grupiraju u Vennove regije
    (isti uzorak pripadnosti kombinacijama), izvlacenje je raspodjela 6 brojeva po regijama,
    dopunski je jedan od preostalih brojeva neke regije. Drugi algoritam od C evaluatora."""
    reg = {}
    for x in range(NN):
        sig = tuple((t >> x) & 1 for t in tickets)
        reg[sig] = reg.get(sig, 0) + 1
    sigs = list(reg)
    sizes = [reg[s] for s in sigs]
    R = len(sigs)
    res = dict(any=0, p4=0, p5=0, p51=0, p6=0, ge_stake=0, ge_prag=0, sum=0)

    def comps(r, left):
        if r == R - 1:
            if left <= sizes[r]:
                yield (left,)
            return
        for v in range(min(left, sizes[r]) + 1):
            for rest in comps(r + 1, left - v):
                yield (v,) + rest

    for xs in comps(0, KK):
        ways = prod(comb(sizes[r], xs[r]) for r in range(R))
        ks = [sum(xs[r] for r in range(R) if sigs[r][i]) for i in range(len(tickets))]
        mk = max(ks)
        for r in range(R):
            nb = sizes[r] - xs[r]
            if nb == 0:
                continue
            w = ways * nb
            cls = [class_of(ks[i], sigs[r][i] == 1) for i in range(len(tickets))]
            res["any"] += w * any(c is not None for c in cls)
            res["p4"] += w * (mk >= 4)
            res["p5"] += w * (mk >= 5)
            res["p6"] += w * (mk == 6)
            res["p51"] += w * any(c in ("6", "5+1") for c in cls)
            if amounts:
                tot = sum(amounts[c] for c in cls if c)
                res["sum"] += w * tot
                res["ge_stake"] += w * (tot >= stake)
                res["ge_prag"] += w * (tot >= prag)
    return res


def pair_formula(m, k):
    """Broj izvlacenja u kojima obje kombinacije (m zajednickih) imaju >= k pogodaka."""
    tot = 0
    rest = NN - (2 * KK - m)
    for c in range(m + 1):
        for a in range(KK - m + 1):
            for b in range(KK - m + 1):
                r = KK - c - a - b
                if 0 <= r <= rest and c + a >= k and c + b >= k:
                    tot += comb(m, c) * comb(KK - m, a) * comb(KK - m, b) * comb(rest, r)
    return tot


def rand_combo():
    return L.to_mask(RNG.sample(range(1, NN + 1), KK))


def near(t, keep):
    """Kombinacija koja s t dijeli tocno keep brojeva."""
    inside = RNG.sample(L.from_mask(t), keep)
    outside = RNG.sample([x for x in range(1, NN + 1) if not (t >> (x - 1)) & 1], KK - keep)
    return L.to_mask(inside + outside)


def run_sa_small(binary, *a, **kw):
    old = L.SA_SAMPLE
    L.SA_SAMPLE = SMALL_SAMPLE
    try:
        return L.run_sa(binary, *a, **kw)
    finally:
        L.SA_SAMPLE = old


# ----------------------------------------------------------------------------- testovi
def test_eval(binary):
    print("\n== Faza 1: evaluator")
    t = L.to_mask(l6.TEST_COMBO)
    st = L.eval_sets(binary, [[t]])[0]
    cls = {}
    for c in L.CLASSES:
        unit = {k: int(k == c) for k in L.CLASSES}
        cls[c] = L.eval_sets(binary, [[t]], unit, 1, 1, detail=False)[0]["sum"]
    exp = L.SINGLE_EXPECTED
    got = {"bilo koji dobitak": st["any"] / 39, "4+": st["p4"] / 39, "5+": st["p5"] / 39, "6": cls["6"] / 39,
           "5+1": cls["5+1"] / 39, "3": cls["3"] / 39}
    for k in exp:
        ok("jedna kombinacija: %s = %s" % (k, L.fmt_int(exp[k])), got[k] == exp[k], "dobiveno %s" % got[k])
    ok("postoci 2,3834 % / 0,13935 % / 0,0028852 %",
       (L.fmt_pct(Fraction(st["any"], L.NOUT)), L.fmt_pct(Fraction(st["p4"], L.NOUT)),
        L.fmt_pct(Fraction(st["p5"], L.NOUT))) == ("2,3834 %", "0,13935 %", "0,0028852 %"))
    H = [comb(KK, k) * comb(NN - KK, KK - k) for k in range(KK + 1)]
    ok("raspodjela pogodaka = C(6,k)*C(39,6-k)", st["H"] == H, str(st["H"]))
    exp_cls = {"6": 39, "5+1": H[5], "5": H[5] * 38, "4": H[4] * 39, "3": H[3] * 39}
    ok("ishodi po razredima (u 317.657.340)", cls == exp_cls,
       ", ".join("%s %s" % (c, L.fmt_int(cls[c])) for c in L.CLASSES))
    ok("zbroj razreda = bilo koji dobitak", sum(cls.values()) == st["any"])
    ok("5+1 ili bolje = 273 ishoda, 6 = 39 ishoda", st["p51"] == 273 and st["p6"] == 39)
    SUMMARY.append("Jedna kombinacija (od 8.145.060 glavnih izvlacenja): bilo koji %s (%s), 4+ %s (%s), 5+ %s (%s), "
                   "6: 1, 5+1: 234 ishoda (6 u glavnim), 3: %s" % (
                       L.fmt_int(st["any"] // 39), L.fmt_pct(Fraction(st["any"], L.NOUT)), L.fmt_int(st["p4"] // 39),
                       L.fmt_pct(Fraction(st["p4"], L.NOUT)), L.fmt_int(st["p5"] // 39),
                       L.fmt_pct(Fraction(st["p5"], L.NOUT)), L.fmt_int(cls["3"] // 39)))
    SUMMARY.append("Ishodi po razredima (od 317.657.340): " + ", ".join("%s %s" % (c, L.fmt_int(cls[c]))
                                                                      for c in L.CLASSES))

    # cinjenica 1
    combos = [[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45], [1, 3, 5, 7, 9, 11]] + \
             [L.from_mask(rand_combo()) for _ in range(5)]
    res = L.eval_sets(binary, [[L.to_mask(c)] for c in combos])
    key = lambda r: (r["any"], r["p4"], r["p5"], r["p51"], r["p6"], tuple(r["H"]))
    ok("cinjenica 1: %d razlicitih kombinacija ima identicne brojeve" % len(combos),
       all(key(r) == key(st) for r in res))

    # neovisna provjera Vennovim prebrojavanjem (do 4 kombinacije, i s velikim preklapanjima)
    amounts = {c: RNG.randrange(0, 5000) for c in L.CLASSES}
    amounts["6"] = 10 ** 8
    cases = []
    for n in (1, 2, 3, 4):
        for _ in range(3):
            s = [rand_combo()]
            while len(s) < n:
                m = near(RNG.choice(s), RNG.choice([0, 1, 2, 3, 4, 5]))
                if m not in s:
                    s.append(m)
            cases.append(s)
    cases.append([L.to_mask([1, 2, 3, 4, 5, 6]), L.to_mask([1, 2, 3, 4, 5, 7]),
                  L.to_mask([1, 2, 3, 4, 8, 9]), L.to_mask([1, 2, 10, 11, 12, 13])])
    stake, prag = 300, 20000
    cres = L.eval_sets(binary, cases, amounts, stake, prag)
    keys = ("any", "p4", "p5", "p51", "p6", "ge_stake", "ge_prag", "sum")
    bad = 0
    for s, cr in zip(cases, cres):
        vr = venn_eval(s, amounts, stake, prag)
        if any(vr[k] != cr[k] for k in keys):
            bad += 1
            print("   razlika:", [L.fmt_combo(m) for m in s], {k: (vr[k], cr[k]) for k in keys if vr[k] != cr[k]})
    ok("C evaluator = neovisno Vennovo prebrojavanje (%d skupova od 1-4 kombinacije, s iznosima)" % len(cases),
       bad == 0)

    # classify (C) = classify (Python, check.py)
    tickets = [rand_combo() for _ in range(6)]
    outs = []
    for _ in range(3000):
        nums = RNG.sample(range(1, NN + 1), KK + 1)
        outs.append((L.to_mask(nums[:KK]), nums[KK]))
    for t in tickets[:2]:
        outs.append((t, RNG.choice([x for x in range(1, NN + 1) if not (t >> (x - 1)) & 1])))
        n5 = near(t, 5)
        missing = [x for x in L.from_mask(t) if not (n5 >> (x - 1)) & 1][0]
        outs.append((n5, missing))
    cc = L.classify_c(binary, tickets, outs)
    py = [[L.classify(t, d, b) for t in tickets] for d, b in outs]
    ok("razredi: C classify = Python classify (%d ishoda x %d kombinacija)" % (len(outs), len(tickets)), cc == py)
    ok("razredi: 6 i 5+1 su zastupljeni u provjeri", any("6" in r for r in py) and any("5+1" in r for r in py))

    # vrijeme punog prolaza
    big = L.random_set(200, [])
    t0 = time.time()
    r200 = L.eval_sets(binary, [big], amounts, 10000, 1000000)[0]
    dt = time.time() - t0
    ok("puni tocan prolaz (200 kombinacija, s iznosima) traje < 3 min", dt < 180, "%.2f s" % dt)
    SUMMARY.append("Puni tocan prolaz za 200 kombinacija s iznosima: %.2f s (C: %.2f s)" % (dt, r200["secs"]))


def test_facts(binary):
    print("\n== Cinjenice 2-4")
    tab = L.pairs_table(binary)
    f4 = {m: (pair_formula(m, 3), pair_formula(m, 4), pair_formula(m, 5)) for m in range(KK)}
    ok("pairs (C) = kombinatorna formula za m = 0..5", tab == f4)
    ok("cinjenica 4: obje 4+ samo ako dijele >= 2 broja", all(tab[m][1] == 0 for m in range(2)) and tab[2][1] > 0)
    ok("cinjenica 4: obje 5+ samo ako dijele >= 4 broja", all(tab[m][2] == 0 for m in range(4)) and tab[4][2] > 0)
    SUMMARY.append("Parovi s m zajednickih, izvlacenja s obje >=3/>=4/>=5: " +
                   "; ".join("m=%d: %s/%s/%s" % (m, L.fmt_int(tab[m][0]), L.fmt_int(tab[m][1]), L.fmt_int(tab[m][2]))
                             for m in range(KK)))
    # 5+ i 5+1 ili bolje: dvije kombinacije istodobno samo ako dijele >= 4 => uz <= 3 zajednicka zbroj je tocan
    sets = []
    for n in (5, 30):
        s = [rand_combo()]
        while len(s) < n:
            m = rand_combo()
            if all(L.popcount(m & x) <= 3 for x in s):
                s.append(m)
        sets.append(s)
    sets.append([L.to_mask([1, 2, 3, 4, 5, 6]), L.to_mask([1, 2, 3, 4, 7, 8])])     # dijele 4
    sets.append([L.to_mask([1, 2, 3, 4, 5, 6]), L.to_mask([1, 2, 3, 4, 5, 7])])     # dijele 5
    res = L.eval_sets(binary, sets)
    ok("5+ = N*235 i 5+1 ili bolje = N*273 (na granici) kad nijedan par ne dijeli vise od 3 broja",
       all(r["p5"] == r["n"] * 235 * 39 and r["p51"] == r["n"] * 273 for r in res[:2]))
    ok("par koji dijeli 4: obje 5+ moguce (%d izvlacenja), 5+1 ili bolje i dalje 2*273" % tab[4][2],
       res[2]["p5"] == (2 * 235 - tab[4][2]) * 39 and res[2]["p51"] == 2 * 273)
    ok("par koji dijeli 5: 5+1 ili bolje ispod granice", res[3]["p51"] < 2 * 273,
       "%d < %d" % (res[3]["p51"], 2 * 273))
    # cinjenica 2 i 3 na slucajnim skupovima razlicitih velicina
    amounts = {c: RNG.randrange(1, 10 ** 6) for c in L.CLASSES}
    one = L.eval_sets(binary, [[rand_combo()]], amounts, 100, 10 ** 5)[0]
    rs = [L.random_set(n, []) for n in (2, 7, 25, 60)]
    rr = L.eval_sets(binary, rs, amounts, 100, 10 ** 5)
    ok("cinjenica 2: P(6) = N/8.145.060 (N = 2, 7, 25, 60)", all(r["p6"] == 39 * r["n"] for r in rr))
    ok("cinjenica 3: zbroj dobitaka = N x zbroj jedne (ocekivani povrat po euru ne ovisi o izboru)",
       all(r["sum"] == r["n"] * one["sum"] for r in rr))
    ok("cinjenica 3: raspodjela pogodaka = N x raspodjela jedne", all(r["H"] == [r["n"] * h for h in one["H"]]
                                                                       for r in rr))


def test_init_sa(binary):
    print("\n== Pocetni skup, SA i pravila (Faza 2, 3)")
    for n in (1, 4, 7, 13, 50, 200):
        out = L.run_sa(binary, n, [], True, 3, [L.new_seed() for _ in range(2)], mode="init")
        good = True
        for info, s in out:
            use = [sum((m >> v) & 1 for m in s) for v in range(NN)]
            q = Fraction(KK * n, NN)
            good &= info["fail"] == 0 and all(abs(u - q) <= 1 for u in use) and not L.rule_violations(s, [], True, 3)
            good &= len(set(s)) == n
        ok("pocetni skup N=%d: svaki broj N*6/45 puta (+-1), pravila zadovoljena" % n, good)
    played = [L.to_mask([1, 9, 17, 25, 33, 41]), L.to_mask([2, 10, 18, 26, 34, 42]),
              L.to_mask([3, 11, 19, 27, 35, 43])]
    for nos, mc in ((True, 3), (False, 3), (True, 5), (True, 2)):
        out = run_sa_small(binary, 9, played, nos, mc, [L.new_seed() for _ in range(4)], steps=300)
        good = all(i["fail"] == 0 and i["check"] == 1 for i, _ in out)
        good &= all(not L.rule_violations(s, played, nos, mc) for _, s in out)
        ok("SA N=9 s 3 uplacene (BEZ_SUSJEDNIH=%s, MAX_ZAJEDNICKIH=%d): pravila i prema played.txt, "
           "samoprovjera brojaca" % (nos, mc), good)
    # rule_violations prepoznaje krsenja
    a, b = L.to_mask([1, 3, 5, 7, 9, 11]), L.to_mask([1, 3, 5, 7, 20, 22])
    ok("provjera pravila: susjedni, zajednicki, duplikat",
       L.rule_violations([L.to_mask([1, 2, 5, 9, 14, 22])], [], True, 3) and
       L.rule_violations([a, b], [], True, 3) and not L.rule_violations([a, b], [], True, 4) and
       L.rule_violations([a], [a], True, 5))
    # SA s vise koraka: rezultat >= prosjek slucajnih i na granici za 5+ (N=10)
    out = run_sa_small(binary, 10, [], True, 3, [L.new_seed() for _ in range(4)], steps=500)
    st = L.eval_sets(binary, [s for _, s in out])
    rs = L.eval_sets(binary, [L.random_set(10, []) for _ in range(20)])
    best5 = max(r["p5"] for r in st)
    ok("SA N=10: P(5+) na granici 10 x 235 glavnih izvlacenja", best5 == 10 * 235 * 39, L.fmt_int(best5))
    ok("SA N=10: P(4+) iznad prosjeka slucajnih", min(r["p4"] for r in st) * 20 > sum(r["p4"] for r in rs))
    # ispravnost sa punim uzorkom iz l6.py (99,97 % izvlacenja): samoprovjera brojaca
    out = L.run_sa(binary, 12, played[:1], True, 3, [L.new_seed() for _ in range(2)], steps=60)
    ok("SA s uzorkom %s izvlacenja: samoprovjera brojaca i pravila" % L.fmt_int(L.SA_SAMPLE),
       all(i["fail"] == 0 and i["check"] == 1 and not L.rule_violations(s, played[:1], True, 3) for i, s in out))


def test_select():
    print("\n== Leksikografski izbor")
    tol_out = L.NOUT // 1_000_000        # 317 ishoda < 0,0001 pp
    cands = [({"p5": 1000, "p4": 5000, "any": 1}, "a"), ({"p5": 1000 - tol_out, "p4": 5500, "any": 1}, "b"),
             ({"p5": 1000 - tol_out - 1, "p4": 9999, "any": 999}, "c"), ({"p5": 1000, "p4": 5500, "any": 0}, "d")]
    picked, ties = L.lexi_select(cands, chooser=lambda pool: sorted(p[1] for p in pool))
    ok("izbor: 5+ s tolerancijom 0,0001 pp, zatim 4+, zatim bilo koji", picked == ["b", "d"] and ties == 2,
       "%s, %d" % (picked, ties))


def test_inputs():
    print("\n== Ulazi")
    vals = [("1234,56", "1234.56"), ("1.234,56", "1234.56"), ("1234.56", "1234.56"), ("10.000", "10000"),
            ("12 500 EUR", "12500"), ("0.125", "0.125"), ("1,5", "1.5"), ("1.500.000", "1500000"), ("", None)]
    ok("iznosi: decimalni zarez/tocka i tisuce", all((str(L.parse_amount(a)) if b else L.parse_amount(a)) == b
                                                     for a, b in vals))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "prizes.csv"
        p.write_text(L.PRIZES_TEMPLATE, encoding="utf-8")
        a, msgs = L.load_prizes(p)
        ok("prizes.csv predlozak (razredi 6, 5+1, 5, 4, 3): prazni iznosi => preskace se",
           a is None and msgs and L.PRIZES_TEMPLATE == "razred,iznos_eur\n6,\n5+1,\n5,\n4,\n3,\n")
        p.write_text("razred;iznos_eur\n6;1.000.000,00\n5+1;12.345,67\n5;1500\n4;40,5\n3;2\n", encoding="utf-8")
        a, _ = L.load_prizes(p)
        ok("prizes.csv s ';' i decimalnim zarezom", a and a["6"] == 100_000_000 and a["5+1"] == 1_234_567 and
           a["4"] == 4050 and a["3"] == 200)
        p.write_text("razred,iznos_eur\n6,\"1.000.000,00\"\n5+1,5,50\n5,1\n4,1\n3,1\n", encoding="utf-8")
        a, _ = L.load_prizes(p)
        ok("prizes.csv s ',' i nenavodnim decimalnim zarezom (5+1,5,50)", a and a["5+1"] == 550)
        p.write_text("razred,iznos_eur\n7,1\n6,1\n5+1,1\n5,1\n4,1\n3,1\n", encoding="utf-8")
        try:
            L.load_prizes(p)
            unknown = False
        except L.InputError:
            unknown = True
        ok("prizes.csv: nepoznat razred (7) se odbija", unknown)
        pl = Path(td) / "played.txt"
        pl.write_text("# komentar\n1 5 9 14 22 30\n\n2,6,11,17,23,45\n", encoding="utf-8")
        ok("played.txt: razmaci, zarezi, komentari", L.load_played(pl) == [L.to_mask([1, 5, 9, 14, 22, 30]),
                                                                          L.to_mask([2, 6, 11, 17, 23, 45])])
        bad_ok = True
        for line in ("1 2 3 4 5", "1 2 3 4 5 46", "1 1 2 3 4 5", "a b c d e f", "1 2 3 4 5 6 7"):
            pl.write_text(line + "\n", encoding="utf-8")
            try:
                L.load_played(pl)
                bad_ok = False
            except L.InputError:
                pass
        ok("played.txt: neispravni retci se odbijaju", bad_ok)
        h = Path(td) / "history.csv"
        h.write_text("datum,b1,b2,b3,b4,b5,b6,dopunski\n12.12.2026,3,8,15,21,27,44,11\n"
                     "2026-12-09,1,2,10,17,23,45,5\nlos,1,2,3\n2026-12-06,1,2,3,4,5,6,6\n", encoding="utf-8")
        draws, skipped = L.load_history(h)
        ok("history.csv: datum se preskace, losi retci odbacuju", len(draws) == 2 and skipped == 2 and
           draws[0] == (L.to_mask([3, 8, 15, 21, 27, 44]), 11))


def test_xlsx():
    print("\n== xlsx")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "k.xlsx"
        combos = L.random_set(6, [])
        rows = [[i + 1] + L.from_mask(m) + [3, "NE"] for i, m in enumerate(combos)]
        L.write_xlsx(p, "kombinacije", L.XLSX_HEADERS, rows)
        back = L.read_xlsx(p, "kombinacije")
        ok("xlsx: stupci br | B1-B6 | max_zajednickih | susjedni",
           L.XLSX_HEADERS == ["br", "B1", "B2", "B3", "B4", "B5", "B6", "max_zajednickih", "susjedni"])
        ok("xlsx: zapis i citanje (vlastiti citac)", back[0] == L.XLSX_HEADERS and back[1:] == rows)
        ok("xlsx: citanje kombinacija", L.read_combinations_xlsx(p) == combos)
        try:
            import openpyxl
        except ImportError:
            print("     (openpyxl nije instaliran: preskacem provjeru s openpyxl)")
            return
        wb = openpyxl.load_workbook(p)
        ws = wb["kombinacije"]
        vals = [list(r) for r in ws.iter_rows(values_only=True)]
        no_formula = all(not (isinstance(c.value, str) and c.value.startswith("=")) for r in ws.iter_rows() for c in r)
        ok("xlsx: openpyxl cita isti sadrzaj, jedan list 'kombinacije', bez formula",
           wb.sheetnames == ["kombinacije"] and vals == [L.XLSX_HEADERS] + rows and no_formula)
        p2 = Path(td) / "resaved.xlsx"
        wb.save(p2)                                     # openpyxl sprema dijeljene tekstove
        ok("xlsx: citanje nakon ponovnog spremanja (dijeljeni tekstovi)", L.read_combinations_xlsx(p2) == combos)


def test_backtest_fn():
    print("\n== Backtest (samo informativno)")
    t = L.to_mask([1, 2, 3, 4, 5, 6])
    draws = [(L.to_mask([1, 2, 3, 4, 5, 6]), 7),       # 6
             (L.to_mask([1, 2, 3, 4, 5, 9]), 6),       # 5+1
             (L.to_mask([1, 2, 3, 4, 5, 9]), 10),      # 5
             (L.to_mask([1, 2, 3, 4, 10, 11]), 6),     # 4
             (L.to_mask([1, 2, 3, 12, 13, 14]), 6),    # 3
             (L.to_mask([1, 2, 20, 21, 22, 23]), 3)]   # nista
    cl = [L.classify(t, d, b) for d, b in draws]
    amounts = {"6": 100_000_000, "5+1": 1_000_000, "5": 100_000, "4": 1_500, "3": 200}
    r = l6.backtest(draws, [t], amounts)
    ok("backtest: razredi 6 / 5+1 / 5 / 4 / 3 / nista i zbroj dobitaka",
       cl == ["6", "5+1", "5", "4", "3", None] and r == {"any": 5, "p4": 4, "p5": 3,
                                                       "total": 100_000_000 + 1_000_000 + 100_000 + 1_500 + 200})


def test_report_layout():
    print("\n== report.md: jedna stranica i za velik N, tablica portfelja")
    from decimal import Decimal as D
    n, m = 300, 200
    st = {"any": L.NOUT - 5, "p4": 170_000_000, "p5": 4_000_000, "p51": n * 273, "p6": n * 39, "ge_stake": 0,
          "ge_prag": 0}
    rnd = {k: Fraction(v) for k, v in st.items()}
    bnd = {k: min(L.NOUT, v) for k, v in st.items()}
    played = L.random_set(m, [])
    combos = L.random_set(n, played)
    pf = {"M": m, "played": dict(st), "chosen": dict(st), "rand": dict(rnd), "bounds": dict(bnd), "played_maxc": 4}
    ctx = {"cfg": {"BUDZET_EUR": D(75), "CIJENA": D("0.25"), "BEZ_SUSJEDNIH": False, "MAX_ZAJEDNICKIH": 5,
                   "PRAG_VELIKI": D(10000)},
           "N": n, "combos": combos, "stake": D(75), "played": played, "when": "19.12.2026. 21:00",
           "chosen_stats": st, "rand_avg": rnd, "bounds": bnd,
           "costs": {"BEZ_SUSJEDNIH": "isključeno", "MAX_ZAJEDNICKIH": "ne ograničava (5)"},
           "amounts": None, "exp_return": None, "union": st,
           "backtest": {"draws": 10, "set": {"any": 9, "p4": 3, "p5": 0}, "rand": {"any": 8, "p4": 2, "p5": 0},
                        "played": {"any": 9, "p4": 2, "p5": 0}, "portfolio": {"any": 10, "p4": 5, "p5": 1},
                        "rand_portfolio": {"any": 9, "p4": 4, "p5": 0}},
           "runs": 20, "portfolio": pf}
    rep = l6.build_report(ctx)
    ok("report.md za N=300 uz 200 uplacenih: najvise 60 redaka, bez popisa (upucuje na xlsx), tablica portfelja, "
       "backtest portfelja", len(rep.splitlines()) <= 60 and "```" not in rep and "kombinacije.xlsx" in rep and
       "Uplaćene + nove (500)" in rep and "Portfelj: 10 / 5 / 1" in rep and "300 kombinacija" in rep,
       "%d redaka" % len(rep.splitlines()))
    ok("bez iznosa i bez aktivnih pravila nema napomena o procjeni iznosa ni o trošku pravila",
       "parimutuelni" not in rep and "Trošak pravila =" not in rep and "isključeno" in rep)
    # napomena o cinjenici 4: kad su svi parovi <= 3 zajednicka, razlog ovisi o tome je li to nametnulo pravilo
    small = dict(ctx, N=2, combos=[L.to_mask(range(1, 7)), L.to_mask(range(7, 13))], played=[L.to_mask(range(13, 19))],
                 portfolio=dict(pf, M=1, played_maxc=0))
    rep_free = l6.build_report(small)
    rep_rule = l6.build_report(dict(small, cfg=dict(ctx["cfg"], MAX_ZAJEDNICKIH=3),
                                    costs={"BEZ_SUSJEDNIH": "isključeno",
                                           "MAX_ZAJEDNICKIH": {"any": Fraction(0), "p4": Fraction(0), "p5": Fraction(0)}}))
    ok("činjenica 4 u izvještaju: bez pravila 'postigla optimizacija', uz MAX_ZAJEDNICKIH = 3 'slijedi iz pravila'; "
       "trošak pravila samo kad je izračunat",
       "to je postigla optimizacija" in rep_free and "slijedi iz pravila" not in rep_free and
       "slijedi iz pravila MAX_ZAJEDNICKIH" in rep_rule and "Trošak pravila =" in rep_rule)


def test_izbor(binary):
    print("\n== izbor.py: nabrajanje izvlacenja, pretraga prema potpunom pretrazivanju, cijeli tok")
    try:
        import numpy as np
    except ImportError:
        ok("izbor.py treba numpy (nije instaliran)", False)
        return
    import itertools
    import izbor
    space = izbor.build_space(np)
    edge = izbor.colex_rank(space, np.array([L.to_mask(range(1, 7)), L.to_mask(range(40, 46))], dtype=np.uint64))
    ok("colex rang: 1-6 -> 0, 40-45 -> 8.145.059", [int(x) for x in edge] == [0, L.NDRAWS - 1],
       str([int(x) for x in edge]))
    tickets = [rand_combo() for _ in range(3)]
    sizes = {k: [len(izbor.draw_ids(space, t, k)) for t in tickets] for k in (5, 4, 3)}
    uniq = all(len(np.unique(izbor.draw_ids(space, t, k))) == len(izbor.draw_ids(space, t, k))
               for t in tickets for k in (3, 4, 5))
    ok("po kombinaciji: 235 izvlacenja s 5+, 11.350 s 4+, 194.130 s 3+, bez ponavljanja",
       sizes == {5: [235] * 3, 4: [11_350] * 3, 3: [194_130] * 3} and uniq)
    st = L.eval_sets(binary, [tickets], detail=False)[0]
    un = {k: len(np.unique(np.concatenate([izbor.draw_ids(space, t, k) for t in tickets]))) for k in (5, 4, 3)}
    ok("unija nabrojanih izvlacenja = C evaluator (5+, 4+, bilo koji) za 3 slucajne kombinacije",
       (un[5] * L.NBON, un[4] * L.NBON, un[3] * L.NBON) == (st["p5"], st["p4"], st["any"]))

    def brute(played, cands, n, maxc):
        subs = [s for s in itertools.combinations(range(len(cands)), n)
                if all(L.popcount(cands[a] & cands[b]) <= maxc for a, b in itertools.combinations(s, 2))]
        ev = L.eval_sets(binary, [played + [cands[i] for i in s] for s in subs], detail=False)
        return max(((e["p5"], e["p4"], e["any"]) for e in ev), default=None), len(subs)

    def instance(maxc):
        """9 kandidata + 2 uplacene iz malog bazena brojeva (jaka preklapanja); uz pravilo: postoji dopusten
        izbor 4 od 9, a pravilo neke izbore iskljucuje."""
        while True:
            pool = RNG.sample(range(1, NN + 1), 11 if maxc == KK - 1 else 15)
            allc = list({L.to_mask(RNG.sample(pool, KK)) for _ in range(40)})
            played, cands = allc[:2], allc[2:11]
            if len(cands) < 9 or any(L.popcount(c & q) > maxc for c in cands for q in played):
                continue
            best, nsub = brute(played, cands, 4, maxc)
            if best is not None and (maxc == KK - 1 or nsub < comb(9, 4)):
                return played, cands, best, nsub

    for maxc in (5, 3):
        found = []
        for _ in range(2):
            played, cands, best, nsub = instance(maxc)
            conf = None
            if maxc < KK - 1:
                conf = np.array([[i != j and L.popcount(a & b) > maxc for j, b in enumerate(cands)]
                                 for i, a in enumerate(cands)], dtype=np.int32)
            runs = izbor.search(space, cands, played, 4, np.ones(len(cands), dtype=bool), conf,
                                [L.new_seed() for _ in range(20)])
            good = [r for r in runs if not r["fail"]]
            evr = L.eval_sets(binary, [played + [cands[i] for i in r["sel"]] for r in good], detail=False) if good else []
            got = max(((e["p5"], e["p4"], e["any"]) for e in evr), default=None)
            same = all((e["p5"], e["p4"], e["any"]) == tuple(L.NBON * r[k] for k in ("V5", "V4", "V3"))
                       for e, r in zip(evr, good))
            legal = all(L.popcount(cands[a] & cands[b]) <= maxc for r in good
                        for a, b in itertools.combinations(r["sel"], 2))
            found.append(got == best and same and legal and nsub > 0)
        ok("pretraga (izbor 4 od 9, 2 primjera, MAX_ZAJEDNICKIH = %d) = leksikografski optimum potpunog pretrazivanja; "
           "brojaci = C evaluator; pravilo postovano" % maxc, all(found))

    def run_izbor(d, src):
        p = subprocess.run([sys.executable, str(HERE / "izbor.py"), "--dir", str(d), "--iz", str(src)],
                           capture_output=True, text=True, timeout=1800)
        return p.returncode, p.stdout + p.stderr

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        cands = L.random_set(8, [])
        played = L.random_set(2, cands)
        src = d / "kandidati.xlsx"
        L.write_xlsx(src, "kombinacije", L.XLSX_HEADERS,
                     [[i + 1] + L.from_mask(m) + [0, "NE"] for i, m in enumerate(cands)])
        (d / "played.txt").write_text("".join(L.fmt_combo(p) + "\n" for p in played), encoding="utf-8")
        write_cfg(d, 3, 0.5, 0.25, "BEZ_SUSJEDNIH = False\nMAX_ZAJEDNICKIH = 5\n")
        code, out = run_izbor(d, src)
        ok("izbor.py: budzet 3 x 0,25 > 0,50 => stop, nista nije izabrano", code == 3 and "budzet premasen" in out
           and not (d / "kombinacije.xlsx").exists())
        write_cfg(d, 9, 5, 0.25, "BEZ_SUSJEDNIH = False\nMAX_ZAJEDNICKIH = 5\n")
        code, out = run_izbor(d, src)
        ok("izbor.py: N = 9 > 8 kandidata => stop", code == 2 and "dostupno samo 8" in out)
        write_cfg(d, 3, 0.75, 0.25, "BEZ_SUSJEDNIH = False\nMAX_ZAJEDNICKIH = 5\n")
        t0 = time.time()
        code, out = run_izbor(d, src)
        rows = L.read_combinations_xlsx(d / "kombinacije.xlsx") if (d / "kombinacije.xlsx").exists() else []
        rep = (d / "report.md").read_text(encoding="utf-8") if (d / "report.md").exists() else ""
        ok("izbor.py: cijeli tok (3 od 8 uz 2 uplacene): izlaz 0, 3 kombinacije iz kandidata, izvjestaj",
           code == 0 and len(rows) == 3 and set(rows) <= set(cands) and "Uplaćene + izabranih 3 (5)" in rep and
           len(rep.splitlines()) <= 60 and "brojaci pretrage = C evaluator" in out,
           "%.0f s" % (time.time() - t0) if code == 0 else out[-400:])


def test_konacno(binary):
    print("\n== konacno.py: uplacene + izabrane u jednoj tablici")
    import konacno
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        played = L.random_set(3, [])
        new = L.random_set(2, played)
        src = d / "nove.xlsx"
        L.write_xlsx(src, "kombinacije", L.XLSX_HEADERS,
                     [[i + 1] + L.from_mask(m) + [0, "NE"] for i, m in enumerate(new)])
        (d / "played.txt").write_text("".join(L.fmt_combo(p) + "\n" for p in played), encoding="utf-8")
        (d / "dup.txt").write_text(L.fmt_combo(new[0]) + "\n", encoding="utf-8")
        write_cfg(d, 2, 0.5, 0.25)

        def run(played_file, out, *extra):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = konacno.main(["--played", str(d / played_file), "--nove", str(src), "--dir", str(out)]
                                    + list(extra))
            return code, buf.getvalue()

        out = d / "out"
        code, txt = run("played.txt", out)
        rows = L.read_xlsx(out / "kombinacije.xlsx", "kombinacije") if (out / "kombinacije.xlsx").exists() else [[]]
        rep = (out / "report.md").read_text(encoding="utf-8") if (out / "report.md").exists() else ""
        allc = played + new
        mc = [max(L.popcount(a & b) for j, b in enumerate(allc) if j != i) for i, a in enumerate(allc)]
        exp = [[i + 1] + L.from_mask(m) + [mc[i], "DA" if L.has_consecutive(m) else "NE",
                                           "odigrana" if i < 3 else "za uplatu"] for i, m in enumerate(allc)]
        ok("konacno.py: izlaz 0; br 1-3 uplacene, 4-5 izabrane, istim redom; max_zajednickih, susjedni, status",
           code == 0 and rows[0] == L.XLSX_HEADERS + ["status"] and rows[1:] == exp, "" if code == 0 else txt[-300:])
        st = L.eval_sets(binary, [allc], detail=False)[0]
        ok("konacno.py: izvjestaj = C evaluator za svih 5 (bilo koji, 4+, 5+, 5+1, P(6)) i ulog 2 x 0,25",
           all(L.fmt_pct(Fraction(st[k], L.NOUT)) in rep for k in ("any", "p4", "p5", "p51"))
           and L.fmt_odds(st["p6"]) in rep and "2 × 0,25 EUR = 0,50 EUR" in rep and len(rep.splitlines()) <= 60)
        code, txt = run("dup.txt", d / "out2")
        ok("konacno.py: ista kombinacija u played.txt i u izabranima => stop (2), nista se ne zapisuje",
           code == 2 and "NIJE NAPRAVLJENO" in txt and not (d / "out2").exists())
        code, txt = run("played.txt", d / "out3", "--config", str(d / "nema.py"))
        ok("konacno.py: bez config.py (CIJENA) => stop (2), nista se ne zapisuje",
           code == 2 and "ne postoji" in txt and not (d / "out3").exists())


def test_sustav(binary):
    print("\n== sustav.py / sustav.c: puni sustavi i Joker")
    import sustav as SU
    try:
        sbin = L.ensure_binary(name="sustav")
    except L.EvalError as e:
        ok("sustav.c se prevodi", False, str(e))
        return
    rng = secrets.SystemRandom()
    for K in (7, 8):
        good, lines, _ = SU.phase_sustav(binary, sbin, K, rng)
        ok("K = %d: jedan sustav i parna preklapanja m = 0..%d: formula = sustav.c = l6eval" % (K, K), good,
           " | ".join(lines))
    # jaka preklapanja (bazen od 11 brojeva): brojaci = l6eval
    pool = rng.sample(range(1, NN + 1), 11)
    systems = list({L.to_mask(rng.sample(pool, 7)) for _ in range(5)})
    ev = L.eval_sets(binary, [[t for s in systems for t in SU.expand(s)]], detail=False)[0]
    ok("sustav.c count: %d sustava iz 11 brojeva (velika preklapanja) = l6eval (5+, 4+, bilo koji)" % len(systems),
       SU.c_count(sbin, systems, 7) == {k: ev[k] for k in ("p5", "p4", "any")})
    # pretraga: brojaci = l6eval i potpuna provjera lokalnog optimuma (svaki susjed prebrojen ispocetka)
    for nosusj, maxc in ((False, 5), (True, 1)):
        runs = SU.c_search(sbin, 3, 7, nosusj, maxc, [L.new_seed() for _ in range(2)], 1_000_000)
        evr = L.eval_sets(binary, [[t for s in r["sys"] for t in SU.expand(s)] for r in runs], detail=False)
        same = all((e["p5"], e["p4"], e["any"]) == tuple(L.NBON * r[k] for k in ("V5", "V4", "V3"))
                   for e, r in zip(evr, runs))
        legal = all(not (nosusj and L.has_consecutive(s)) for r in runs for s in r["sys"]) and \
            all(max(SU.max_common_sys(r["sys"])) <= maxc for r in runs)
        chk = [SU.run_c(sbin, "check", "3 7 %d %d %s\n" % (1 if nosusj else 0, maxc, " ".join(map(str, r["sys"]))))
               .split() for r in runs]
        local = all(int(c[5]) == 0 and int(c[4]) > 0 and [int(v) for v in c[1:4]] == [r["V5"], r["V4"], r["V3"]]
                    for c, r in zip(chk, runs))
        ok("pretraga (3 sustava, BEZ_SUSJEDNIH = %s, MAX_ZAJEDNICKIH = %d): vlastite provjere, brojaci = l6eval, "
           "pravila postovana, lokalni optimum (%s susjeda prebrojeno ispocetka, nijedan bolji)"
           % (nosusj, maxc, "/".join(c[4] for c in chk)), all(r["ok"] for r in runs) and same and legal and local)
    # Joker
    js = SU.joker_set(10, rng)
    f, e = SU.joker_formula(js), SU.joker_enum(js)
    ok("Joker: 10 brojeva, na svakom mjestu sve znamenke 0-9; P(>= k zdesna/slijeva) = 10 / 10^k (nabrajanje = formula)",
       all(len({x[q] for x in js}) == 10 for q in range(6)) and f == e and
       f["desno"] == f["lijevo"] == [min(10 ** 6, 10 * 10 ** (6 - k)) for k in range(1, 7)])
    rnd = ["000001", "100001", "123456", "123450", "923456"]
    ok("Joker: skup s ponovljenim zavrsecima/pocecima: nabrajanje svih 10^6 = formula", SU.joker_formula(rnd) ==
       SU.joker_enum(rnd) == {"desno": [300000, 30000, 3000, 300, 30, 5], "lijevo": [300000, 40000, 4000, 400, 40, 5]})
    # xlsx s vise listova
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v.xlsx"
        a = [["br", "B1"], [[1, 5], [2, 7]]]
        L.write_xlsx_sheets(p, [("sustavi", *a), ("kombinacije", L.XLSX_HEADERS, [[1, 1, 2, 3, 4, 5, 6, 5, "DA"]]),
                                ("joker", ["br", "joker"], [[1, "012345"]])])
        good = L.read_xlsx(p, "sustavi") == [a[0]] + a[1] and L.read_xlsx(p, "joker") == [["br", "joker"], [1, "012345"]] \
            and L.read_combinations_xlsx(p) == [L.to_mask(range(1, 7))]
        try:
            import openpyxl
            wb = openpyxl.load_workbook(p)
            good &= wb.sheetnames == ["sustavi", "kombinacije", "joker"] and wb["joker"]["B2"].value == "012345"
        except ImportError:
            pass
        ok("xlsx s tri lista (sustavi, kombinacije, joker): vlastiti citac i openpyxl, Joker kao tekst (vodeca nula)", good)

    def run_su(d):
        q = subprocess.run([sys.executable, str(HERE / "sustav.py"), "--dir", str(d)], capture_output=True, text=True,
                           timeout=1800)
        return q.returncode, q.stdout + q.stderr

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        code, out = run_su(d)
        ok("sustav.py: bez config.py => predlozak i stop (2)", code == 2 and (d / "config.py").exists()
           and "N = None" in (d / "config.py").read_text(encoding="utf-8"))
        cfg = ("N = 2\nK = 7\nCIJENA = 0.25\nBUDZET_EUR = %s\nJOKER_N = 3\nCIJENA_JOKER = %s\n"
               "BEZ_SUSJEDNIH = False\nMAX_ZAJEDNICKIH = 5\n")
        (d / "config.py").write_text(cfg % (3.5, "0.5"), encoding="utf-8")
        code, out = run_su(d)
        ok("sustav.py: 2 x 7 x 0,25 + Joker 3 x 0,50 = 5,00 > 3,50 => stop (3), nista se ne zapisuje",
           code == 3 and "budzet premasen" in out and not (d / "kombinacije.xlsx").exists())
        (d / "config.py").write_text(cfg % (5, "None"), encoding="utf-8")
        (d / "played.txt").write_text("1 2 3 4 5 6\n", encoding="utf-8")
        code, out = run_su(d)
        ok("sustav.py: played.txt nije prazan => stop (2)", code == 2 and "nista nije" in out)
        (d / "played.txt").write_text(L.PLAYED_TEMPLATE, encoding="utf-8")
        t0 = time.time()
        code, out = run_su(d)
        x = d / "kombinacije.xlsx"
        sus = L.read_xlsx(x, "sustavi") if x.exists() else [[]]
        kom = L.read_combinations_xlsx(x) if x.exists() else []
        jok = L.read_xlsx(x, "joker") if x.exists() else [[]]
        rep = (d / "report.md").read_text(encoding="utf-8") if (d / "report.md").exists() else ""
        systems = [L.to_mask(r[1:8]) for r in sus[1:]] if len(sus) == 3 else []
        exp = [t for s in systems for t in SU.expand(s)]
        st = L.eval_sets(binary, [exp], detail=False)[0] if exp else {}
        good = (code == 0 and sus[0] == ["br"] + ["B%d" % i for i in range(1, 8)] + ["max_zajednickih", "susjedni"]
                and len(sus) == 3 and kom == exp and len(set(kom)) == 14 and len(jok) == 4
                and all(re.fullmatch(r"\d{6}", str(r[1])) for r in jok[1:])
                and all(len({str(r[1])[q] for r in jok[1:]}) == 3 for q in range(6))
                and L.fmt_pct(Fraction(st.get("p4", 0), L.NOUT)) in rep and len(rep.splitlines()) <= 60
                and "nisu provjerena" in rep)
        ok("sustav.py: cijeli tok (2 sustava, 3 Jokera): izlaz 0; listovi sustavi/kombinacije/joker; izvjestaj = "
           "C evaluator; najvise jedna stranica", good, "%.0f s" % (time.time() - t0) if code == 0 else out[-500:])
        buf = io.StringIO()
        with redirect_stdout(buf):
            c2 = check.main([str(v) for v in L.from_mask(exp[0])] + [str(next(v for v in range(1, NN + 1)
                                                                            if v not in L.from_mask(exp[0])))]
                            + ["--dir", str(d), "--joker", str(jok[1][1]) if len(jok) > 1 else "000000"])
        txt = buf.getvalue()
        ok("check.py --joker na izlazu sustav.py: 14 kombinacija, prva ima 6 pogodaka, Joker 1 pogada 6 zdesna i slijeva",
           c2 == 0 and "kombinacije.xlsx (14)" in txt and "pogodaka 6" in txt and "zdesna 6   slijeva 6" in txt)


def run_l6(d, timeout=1800):
    env = dict(os.environ, L6_REFINE_STEPS="20")
    p = subprocess.run([sys.executable, str(HERE / "l6.py"), "--dir", str(d)], capture_output=True, text=True,
                       timeout=timeout, env=env)
    return p.returncode, p.stdout + p.stderr


def write_cfg(d, n, budget, price, extra=""):
    text = (L.CONFIG_TEMPLATE.replace("N = None   ", "N = %s   " % n)
            .replace("CIJENA = None   ", "CIJENA = %s   " % price)
            .replace("BUDZET_EUR = None   ", "BUDZET_EUR = %s   " % budget))
    (d / "config.py").write_text(text + extra, encoding="utf-8")


def test_program():
    print("\n== l6.py: config, budzet, predlosci, cijeli tok (privremeni direktorij)")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        code, out = run_l6(d)
        ok("bez config.py: predlosci config.py/prizes.csv/played.txt, ispis sto upisati, stop",
           code == 2 and all((d / f).exists() for f in ("config.py", "prizes.csv", "played.txt")) and
           "NIJE POKRENUTO" in out.splitlines()[0] and "N = " in out and "CIJENA" in out and "BUDZET_EUR" in out
           and not (d / "kombinacije.xlsx").exists())
        before = (d / "config.py").read_text(encoding="utf-8")
        code, out = run_l6(d)
        ok("config.py bez N, CIJENA i BUDZET_EUR: ne prepisuje se, stop", code == 2 and
           (d / "config.py").read_text(encoding="utf-8") == before)
        (d / "config.py").write_text(before.replace("N = None", "N = __"), encoding="utf-8")
        code, out = run_l6(d)
        ok("N = __ smatra se neupisanim", code == 2 and "nisu upisani N, CIJENA, BUDZET_EUR" in out)
        write_cfg(d, 5, 4, 1.0)
        code, out = run_l6(d)
        ok("budzet: 5 x 1,00 > 4,00 => stop, nista nije generirano", code == 3 and "budzet premasen" in out and
           not (d / "kombinacije.xlsx").exists() and not (d / "report.md").exists())
        write_cfg(d, 201, 50, 0.25)
        code, out = run_l6(d)
        ok("budzet: 201 x 0,25 = 50,25 > 50,00 => stop (nikad vise od upisanog)", code == 3 and "50,25" in out)
        write_cfg(d, 200, 50, 0.3)
        code, out = run_l6(d)
        ok("budzet: 200 x 0,30 = 60,00 > 50,00 => stop", code == 3 and "60,00" in out)
        write_cfg(d, 5, 10, 1.0, "MAX_ZAJEDNICKIH = 6\n")
        code, out = run_l6(d)
        ok("neispravan MAX_ZAJEDNICKIH (6 > 5) => stop", code == 2 and "MAX_ZAJEDNICKIH" in out)
        write_cfg(d, 3, 3, 1.0)
        (d / "played.txt").write_text("1 2 3 4 5\n", encoding="utf-8")
        code, out = run_l6(d)
        ok("neispravan played.txt => stop", code == 2 and "played.txt" in out)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        write_cfg(d, 3, 1, 0.25)
        played = [L.to_mask([1, 9, 17, 25, 33, 41])]
        (d / "played.txt").write_text("1 9 17 25 33 41\n", encoding="utf-8")
        (d / "prizes.csv").write_text("razred,iznos_eur\n6,\"1.500.000,00\"\n5+1,\"30.000,00\"\n5,\"1.000,00\"\n"
                                      "4,\"15,00\"\n3,\"2,00\"\n", encoding="utf-8")
        (d / "history.csv").write_text("datum,b1,b2,b3,b4,b5,b6,dopunski\n2026-12-17,6,16,23,28,39,40,24\n"
                                       "2026-12-13,5,21,29,31,39,45,37\n", encoding="utf-8")
        t0 = time.time()
        code, out = run_l6(d)
        dt = time.time() - t0
        good = ok("cijeli tok N=3 (s played, prizes, history): izlazni kod 0", code == 0, "%.0f s" % dt)
        if not good:
            print(out)
            return
        combos = L.read_combinations_xlsx(d / "kombinacije.xlsx")
        rows = L.read_xlsx(d / "kombinacije.xlsx", "kombinacije")
        ok("kombinacije.xlsx: 3 retka, B1-B6 uzlazno, pravila (i prema played.txt)",
           len(combos) == 3 and all(r[1:7] == sorted(r[1:7]) for r in rows[1:]) and
           not L.rule_violations(combos, played, True, 3))
        mc = L.max_common(combos, played)
        ok("kombinacije.xlsx: max_zajednickih i susjedni (DA/NE) tocni",
           [r[7] for r in rows[1:]] == mc and all(r[8] == ("DA" if L.has_consecutive(m) else "NE")
                                                 for r, m in zip(rows[1:], combos)))
        rep = (d / "report.md").read_text(encoding="utf-8")
        ok("report.md: najvise jedna stranica, code blok, tablica, ulog i ocekivani gubitak, napomena o procjeni",
           len(rep.splitlines()) <= 60 and rep.count("```") == 2 and "| P(5+) |" in rep and
           "očekivani gubitak" in rep and "procjene" in rep and "parimutuel" in rep and "Backtest" in rep and
           "u nedjelju 20.12.2026" in rep and "0,25 EUR" in rep)
        ok("report.md: P(6) kao 1 : X (N=3: 1 : 2.715.020)", "1 : 2.715.020" in rep)
        cl = [ln for ln in out.splitlines() if "P(5+)" in ln and "skup" in ln]
        ok("ispis: 5+ na gornjoj granici 3 x 235 x 39 = 27.495 ishoda", cl and "27.495" in cl[0])
        # check.py nad istim direktorijem
        first_nums = L.from_mask(combos[0])
        outside = [x for x in range(1, NN + 1) if x not in first_nums and not any((t >> (x - 1)) & 1 for t in combos)]
        draw_nums = first_nums[:5] + outside[:1]
        bonus = first_nums[5]
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = check.report(d, L.to_mask(draw_nums), bonus)
        rows_by = {(r[0], r[1]): r for r in res["rows"]}
        first = rows_by[("kombinacije.xlsx", 1)]
        exp_prize = {"6": 150_000_000, "5+1": 3_000_000, "5": 100_000, "4": 1500, "3": 200}
        exp_total = sum(exp_prize[c] for c in (L.classify(t, L.to_mask(draw_nums), bonus) for t in played + combos)
                        if c)
        ok("check.py: pogoci, razred 5+1 i ukupni dobitak za played.txt i novi skup",
           first[3] == 5 and first[5] == "5+1" and res["total"] == exp_total and
           len(res["rows"]) == 4 and "played.txt (1)" in buf.getvalue(), "ukupno %s" % L.fmt_eur(
               Decimal(exp_total) / 100))
        p = subprocess.run([sys.executable, str(HERE / "check.py"), "1", "2", "3", "4", "5", "6", "6", "--dir",
                            str(d)], capture_output=True, text=True)
        ok("check.py: dopunski medu izvucenima se odbija", p.returncode == 2)
        p = subprocess.run([sys.executable, str(HERE / "check.py"), "1", "2", "3", "4", "5", "6", "7", "8", "--dir",
                            str(d)], capture_output=True, text=True)
        ok("check.py: 8 brojeva (Loto 7) se odbija", p.returncode == 2)
        SUMMARY.append("Cijeli tok l6.py s privremenom konfiguracijom (N=3, temp direktorij): %.0f s" % dt)
        # bez prizes.csv: predlozak, nastavak, preskace iznose
        (d / "prizes.csv").unlink()
        (d / "history.csv").unlink()
        code, out = run_l6(d)
        rep = (d / "report.md").read_text(encoding="utf-8")
        ok("bez prizes.csv: predlozak s praznim iznosima, nastavlja, preskace sve sto ovisi o iznosima",
           code == 0 and (d / "prizes.csv").read_text(encoding="utf-8") == L.PRIZES_TEMPLATE and
           "nije izračunato" in rep and "P(povrat >= ulog)" not in out and "Backtest" not in rep)


def test_fetch_history():
    """fetch_history.py: citanje stranica izvora (s danom u tjednu); svaki zapis se provjerava zasebno
    (bez dopunskog, broj > 45, neispravan zapis, duplikat datuma); blok zapisa s brojem > 45 = druga igra
    => stop bez history.csv (granica igre se ne pogada)."""
    import fetch_history as FH

    def li(nums, bon=None):
        s = "".join("<li>%d" % x for x in nums)
        return s + ('<li class="dbx"> <li>%d' % bon if bon is not None else "")

    def row(day, wd, no, nums, bon=None, game="Loto 6"):
        return ("<tr class='cy'><td class='cx'>%s  &nbsp; %s %s  (%d) &nbsp; <a class=\"dlx\" href='x'>Winners</a>"
                "</tr><TR><TD class='c1'><ul class='displayball' style='justify-content:center'>%s</ul>"
                "<p style='margin:9px'>Joker: 123456</p></tr>" % (game, day, wd, no, li(nums, bon)))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        cache = d / "cache"
        cache.mkdir()
        (cache / "m_2001-03.html").write_text(
            row("04.03.2001", "Sunday", 18, [2, 3, 18, 21, 32, 40]) +             # bez dopunskog (kao do 1995.)
            row("11.03.2001", "Sunday", 19, [1, 15, 16, 19, 24, 44]), encoding="utf-8")
        (cache / "m_2001-04.html").write_text(
            row("01.04.2001", "Sunday", 21, [7, 13, 17, 22, 36, 45], 30) +
            row("05.04.2001", "Thursday", 22, [7, 13, 17], 30) +                  # neispravan zapis
            row("08.04.2001", "Sunday", 23, [3, 10, 12, 15, 21, 26], 26) +        # dopunski medu brojevima
            row("12.04.2001", "Thursday", 24, [3, 10, 12, 15, 21, 26], 40) +
            row("12.04.2001", "Thursday", 24, [3, 10, 12, 15, 21, 27], 40) +      # dva zapisa za isti datum
            row("15.04.2001", "Sunday", 9, [1, 2, 3, 4, 5, 6, 7], 8, game="Loto 7") +   # druga igra
            row("19.04.2001", "Thursday", 25, [4, 8, 17, 34, 35, 46], 44) +       # pojedinacni broj > 45
            row("22.04.2001", "Sunday", 26, [2, 9, 19, 29, 39, 41]),              # bez dopunskog
            encoding="utf-8")
        (cache / "m_2001-05.html").write_text(row("03.05.2001", "Thursday", 27, [5, 11, 23, 30, 38, 44], 1),
                                              encoding="utf-8")
        out_csv = d / "h.csv"
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = FH.main(["--offline", "--cache", str(cache), "--out", str(out_csv), "--from", "2001-03"])
        lines = out_csv.read_text(encoding="utf-8").splitlines()
        ok("fetch_history: dan u tjednu u retku izvora, samo ispravni zapisi 6/45 + dopunski",
           code == 0 and lines[0] == "datum,b1,b2,b3,b4,b5,b6,dopunski" and
           lines[1:] == ["2001-04-01,7,13,17,22,36,45,30", "2001-05-03,5,11,23,30,38,44,1"],
           " | ".join(lines[1:]))
        txt = buf.getvalue()
        ok("fetch_history: pojedinacni broj > 45 je greska izvora (izbacen, ne rez arhive); neispravni zapisi, "
           "duplikat datuma i zapisi bez dopunskog izbaceni i ispisani, Loto 7 ignoriran",
           "izbaceno 2001-04-05" in txt and "izbaceno 2001-04-08" in txt and "izbaceno 2001-04-12" in txt and
           "izbaceno 2001-04-19" in txt and "izbaceno 3 izvlacenja bez dopunskog" in txt and
           "Zapisa s brojem > 45: 1 (2001-04-19)" in txt and
           "2001-04-15" not in out_csv.read_text(encoding="utf-8"), txt.strip().splitlines()[-1])
        rows, skipped = L.load_history_rows(out_csv)
        ok("fetch_history: history.csv se ucitava u l6 (oznaka = datum)", len(rows) == 2 and skipped == 0 and
           rows[0] == ("2001-04-01", L.to_mask([7, 13, 17, 22, 36, 45]), 30))
        # blok zapisa s brojem > 45 (druga igra): stop, history.csv se ne zapisuje
        cache2 = d / "cache2"
        cache2.mkdir()
        old = [("07.01.2001", [2, 3, 18, 21, 32, 47]), ("11.01.2001", [1, 4, 16, 17, 28, 49]),
               ("14.01.2001", [1, 4, 16, 17, 28, 30]), ("18.01.2001", [5, 9, 46, 47, 48, 49]),
               ("21.01.2001", [3, 13, 23, 33, 43, 48]), ("25.01.2001", [6, 7, 8, 9, 10, 46]),
               ("28.01.2001", [11, 22, 33, 44, 45, 49])]
        (cache2 / "m_2001-01.html").write_text(
            "".join(row(day, "Sunday", i + 1, nums, 12) for i, (day, nums) in enumerate(old)) +
            row("31.01.2001", "Wednesday", 8, [7, 13, 17, 22, 36, 45], 30), encoding="utf-8")
        out2 = d / "h2.csv"
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = FH.main(["--offline", "--cache", str(cache2), "--out", str(out2), "--from", "2001-01"])
        ok("fetch_history: blok zapisa s brojem > 45 (druga igra) => stop, history.csv se ne zapisuje",
           code == 2 and "STOP" in buf.getvalue() and not out2.exists())


def true_triangles(masks):
    """Trojke kombinacija koje se u parovima sijeku u tri razlicita broja (svaki par dijeli najvise 1 broj)."""
    t = 0
    for a, b, c in __import__("itertools").combinations(masks, 3):
        ab, ac, bc = a & b, a & c, b & c
        if ab and ac and bc and L.popcount(ab | ac | bc) == 3:
            t += 1
    return t


def test_dorada(binary):
    print("\n== dorada (sustav.c refine, K = 6), preimenovanje brojeva, konstrukcija.py, kandidati.txt")
    import konstrukcija as KO
    import sustav as SU
    sbin = L.ensure_binary(name="sustav")
    # parna preklapanja K = 6 = formula iz testova = l6eval
    pt = L.pairs_table(binary)
    cp = SU.c_pairs(sbin, 6)
    ok("sustav.c pairs 6: o5/o4/o3 za m = 0..6 = formula = l6eval (o3: m=0 400, m=1 3.700)",
       all(cp[m] == (pair_formula(m, 5), pair_formula(m, 4), pair_formula(m, 3)) for m in range(7)) and
       all((pt[m][1], pt[m][2]) == (cp[m][1], cp[m][0]) for m in range(6)) and cp[0][2] == 400 and cp[1][2] == 3700)
    # brojaci K = 6 = l6eval, i uz velika preklapanja (bazen od 10 brojeva)
    pool = RNG.sample(range(1, NN + 1), 10)
    heavy = list({L.to_mask(RNG.sample(pool, 6)) for _ in range(12)}) + [rand_combo() for _ in range(6)]
    heavy = list(dict.fromkeys(heavy))
    ev = L.eval_sets(binary, [heavy], detail=False)[0]
    ok("sustav.c count K = 6: %d kombinacija (12 iz 10 brojeva) = l6eval (5+, 4+, bilo koji)" % len(heavy),
       SU.c_count(sbin, heavy, 6) == {k: ev[k] for k in ("p5", "p4", "any")})
    # konstante ukljucivanja-iskljucivanja na koje se oslanja konstrukcija.py
    A1 = 194_130

    def v3(sets):
        return SU.c_count(sbin, [L.to_mask(c) for c in sets], 6)["any"] // L.NBON
    consts = [v3([[1, 2, 3, 4, 5, 6], [1, 7, 8, 9, 10, 11], [1, 12, 13, 14, 15, 16]]) - (3 * A1 - 3 * 3700),
              v3([[1, 2, 3, 4, 5, 6], [1, 7, 8, 9, 10, 11], [2, 7, 12, 13, 14, 15]]) - (3 * A1 - 3 * 3700),
              v3([[1, 2, 3, 4, 5, 6], [1, 7, 8, 9, 10, 11], [7, 12, 13, 14, 15, 16]]) - (3 * A1 - 2 * 3700 - 400),
              v3([[1, 2, 3, 7, 8, 9], [1, 4, 5, 10, 11, 12], [2, 4, 6, 13, 14, 15], [3, 5, 6, 16, 17, 18]])
              - (4 * A1 - 6 * 3700 + 4 * 64)]
    ok("ukljucivanje-iskljucivanje: trojka kroz isti broj 0, pravi trokut +64, put 0, cetvorka sa 6 razlicitih "
       "presjeka -1", consts == [0, 64, 0, -1], str(consts))
    # dorada s uplacenima (fiksnima) i pravilima: samoprovjera, pravila i prema uplacenima, brojaci = l6eval, ne gore
    played = [L.to_mask([1, 9, 17, 25, 33, 41]), L.to_mask([2, 10, 18, 26, 34, 42])]
    starts = []
    while len(starts) < 3:
        st = L.random_set(6, played)
        if not L.rule_violations(st, played, True, 2):
            starts.append(st)
    res = L.run_refine(sbin, starts, played, True, 2, [L.new_seed() for _ in starts], steps=150)
    evs = L.eval_sets(binary, [played + r["set"] for r in res] + [played + st for st in starts], detail=False)
    same = all((e["p5"], e["p4"], e["any"]) == tuple(L.NBON * v for v in r["V"]) for e, r in zip(evs, res))
    notworse = all((e["p5"], e["p4"], e["any"]) >= (e0["p5"], e0["p4"], e0["any"]) for e, e0 in zip(evs, evs[3:]))
    ok("dorada N = 6 uz 2 uplacene (BEZ_SUSJEDNIH, MAX_ZAJEDNICKIH = 2): samoprovjera, pravila i prema uplacenima, "
       "brojaci portfelja = l6eval, leksikografski ne gore od pocetka",
       all(r["ok"] for r in res) and same and notworse and
       all(not L.rule_violations(r["set"], played, True, 2) for r in res), "V3 %s -> %s" % (
           [r["V3_0"] for r in res], [r["V"][2] for r in res]))
    # dorada bez uplacenih + potpuna provjera lokalnog optimuma (svaki susjed prebrojen ispocetka)
    st5 = L.random_set(5, [])
    r5 = L.run_refine(sbin, [st5], [], False, 5, [L.new_seed()], steps=200)[0]
    c = SU.run_c(sbin, "check", "5 6 0 5 %s\n" % " ".join(map(str, r5["set"]))).split()
    ok("dorada N = 5: lokalni optimum (%s susjeda prebrojeno ispocetka, nijedan bolji), brojaci isti" % c[4],
       r5["ok"] and int(c[5]) == 0 and [int(v) for v in c[1:4]] == list(r5["V"]))
    # preimenovanje brojeva: iste vjerojatnosti, bez susjednih brojeva, isti presjeci
    st = L.random_set(16, [])
    rl = L.relabel_no_consecutive(st)
    if rl is None:
        ok("preimenovanje 16 slucajnih kombinacija", False, "nije pronadeno")
    else:
        e1, e2 = L.eval_sets(binary, [st, rl[0]])
        ok("preimenovanje 16 slucajnih kombinacija: nijedna nema susjedne brojeve, permutacija 1-45, isti presjeci "
           "parova, sve vjerojatnosti i raspodjela pogodaka iste (l6eval)",
           not any(L.has_consecutive(m) for m in rl[0]) and sorted(rl[1].values()) == list(range(1, NN + 1)) and
           all(e1[k] == e2[k] for k in ("any", "p4", "p5", "p51", "p6")) and e1["H"] == e2["H"] and
           [L.popcount(a & b) for a, b in __import__("itertools").combinations(st, 2)] ==
           [L.popcount(a & b) for a, b in __import__("itertools").combinations(rl[0], 2)])
    star = [L.to_mask([1] + list(range(2 + 5 * k, 7 + 5 * k))) for k in range(8)] + [L.to_mask([1, 42, 43, 44, 45, 2])]
    ok("preimenovanje nemoguce (broj 1 u kombinaciji sa svih 44 ostala) => None",
       L.relabel_no_consecutive(star, tries=2) is None)
    # konstrukcija.py: obje varijante
    good, det = True, []
    for name, edges in KO.VARIJANTE:
        sets = KO.k7_k9(edges)
        m = [L.to_mask(x) for x in sets]
        use = sorted(__import__("collections").Counter(
            __import__("collections").Counter(x for c in sets for x in c).values()).items())
        inter = sorted(__import__("collections").Counter(
            L.popcount(a & b) for a, b in __import__("itertools").combinations(m, 2)).items())
        e = L.eval_sets(binary, [m], detail=False)[0]
        tri = true_triangles(m)
        good &= use == [(2, 39), (3, 6)] and inter == [(0, 63), (1, 57)] and tri == 113 and \
            SU.c_count(sbin, m, 6) == {"p5": 3760 * 39, "p4": 181_600 * 39, "any": 2_877_087 * 39} and \
            (e["p5"], e["p4"], e["any"]) == (3760 * 39, 181_600 * 39, 2_877_087 * 39)
        det.append("%s: %d trokuta" % (name, tri))
    ok("konstrukcija.py K7 + K9 (K3,3 i prizma): 39 brojeva po 2 i 6 po 3 puta, parovi 63 x 0 / 57 x 1, 113 pravih "
       "trokuta, 3+ u 2.877.087 glavnih izvlacenja (sustav.c = l6eval), 4+ i 5+ na granici", good, "; ".join(det))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        write_cfg(d, 16, 4, 0.25)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = KO.main(["--dir", str(d)])
        cs = L.load_candidates(d / L.CANDIDATES_FILE, 16) if code == 0 else []
        write_cfg(d, 15, 4, 0.25)
        with redirect_stdout(io.StringIO()):
            code2 = KO.main(["--dir", str(d)])
        bad = False
        try:
            L.load_candidates(d / L.CANDIDATES_FILE, 15)
        except L.InputError:
            bad = True
        ok("konstrukcija.py: N = 16 => kandidati.txt s 2 skupa po 16; N = 15 => stop (2); kandidati.txt s krivim "
           "brojem kombinacija => greska", code == 0 and len(cs) == 2 and code2 == 2 and bad)
    # cijeli tok l6.py bez uplacenih: BEZ_SUSJEDNIH preimenovanjem, kandidat iz kandidati.txt
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        write_cfg(d, 4, 1, 0.25, "BEZ_SUSJEDNIH = True\nMAX_ZAJEDNICKIH = 5\n")
        (d / L.CANDIDATES_FILE).write_text("# test\n1 2 3 4 5 6\n7 8 9 10 11 12\n13 14 15 16 17 18\n"
                                           "19 20 21 22 23 24\n", encoding="utf-8")
        t0 = time.time()
        code, out = run_l6(d)
        dt = time.time() - t0
        rep = (d / "report.md").read_text(encoding="utf-8") if code == 0 else ""
        combos = L.read_combinations_xlsx(d / "kombinacije.xlsx") if code == 0 else []
        e = L.eval_sets(binary, [combos], detail=False)[0] if combos else {}
        ok("cijeli tok N = 4 bez uplacenih: BEZ_SUSJEDNIH preimenovanjem (trosak 0), 1 skup iz kandidati.txt, "
           "dorada; nijedna kombinacija nema susjedne brojeve; 3+ na najboljem (4 bez zajednickih brojeva)",
           code == 0 and "BEZ_SUSJEDNIH bez troška" in rep and "0 (preimenovanje)" in rep and
           "1 skup iz kandidati.txt" in rep and "dorađen kaljenjem" in rep and
           not any(L.has_consecutive(m) for m in combos) and e.get("any") == (4 * A1 - 6 * 400) * L.NBON,
           "%.0f s" % dt)
        if code != 0:
            print(out)


def main():
    t0 = time.time()
    binary = L.ensure_binary()
    test_eval(binary)
    test_facts(binary)
    test_init_sa(binary)
    test_select()
    test_inputs()
    test_xlsx()
    test_backtest_fn()
    test_report_layout()
    test_izbor(binary)
    test_konacno(binary)
    test_sustav(binary)
    test_dorada(binary)
    test_fetch_history()
    test_program()
    n_ok = sum(1 for _, g in RESULTS if g)
    print("\n" + "=" * 78)
    print("SAZETAK TESTOVA: %d/%d proslo (%.0f s)" % (n_ok, len(RESULTS), time.time() - t0))
    for s in SUMMARY:
        print("  " + s)
    for name, g in RESULTS:
        if not g:
            print("  PALO: " + name)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
