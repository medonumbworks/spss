#!/usr/bin/env python3
"""tests.py - svi testovi projekta l7.  Pokretanje: python3 tests.py   (izlazni kod 0 = sve proslo)

Pokriva: Fazu 1 (tocni brojevi jedne kombinacije, razredi, neovisna provjera evaluatora
Vennovim prebrojavanjem, vrijeme punog prolaza), cinjenice 1-4, Fazu 2 (pravila, i prema
played.txt), pocetni skup (pojas koristenja), SA (samoprovjera), leksikografski izbor,
ulaze (config/budzet/predlosci/prizes/played/history), xlsx, check.py i cijeli tok l7.py
s privremenom konfiguracijom u privremenom direktoriju, te backtest.py i fetch_history.py
(sinteticka izvlacenja i stranice izvora) i history_tests.py.
"""
import io
import itertools
import secrets
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from fractions import Fraction
from math import comb, prod
from pathlib import Path

import check
import l7lib as L

HERE = Path(__file__).resolve().parent
RESULTS = []
SUMMARY = []
RNG = secrets.SystemRandom()


def ok(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print("%s %s%s" % ("OK  " if cond else "FAIL", name, (" - " + detail) if detail else ""), flush=True)
    return bool(cond)


# ----------------------------------------------------------------------------- neovisni evaluator
def class_of(k, plus):
    if k == 7:
        return "7"
    if k in (4, 5, 6):
        return "%d+1" % k if plus else str(k)
    if k == 3 and plus:
        return "3+1"
    if k == 0 and plus:
        return "0+1"
    return None


def venn_eval(tickets, amounts=None, stake=0, prag=0):
    """Tocno prebrojavanje bez nabrajanja izvlacenja: brojevi se grupiraju u Vennove regije
    (isti uzorak pripadnosti kombinacijama), izvlacenje je raspodjela 7 brojeva po regijama,
    dopunski je jedan od preostalih brojeva neke regije. Drugi algoritam od C evaluatora."""
    reg = {}
    for x in range(L.NN):
        sig = tuple((t >> x) & 1 for t in tickets)
        reg[sig] = reg.get(sig, 0) + 1
    sigs = list(reg)
    sizes = [reg[s] for s in sigs]
    R = len(sigs)
    res = dict(any=0, p4=0, p5=0, p6=0, p61=0, p7=0, ge_stake=0, ge_prag=0, sum=0)

    def comps(r, left):
        if r == R - 1:
            if left <= sizes[r]:
                yield (left,)
            return
        for v in range(min(left, sizes[r]) + 1):
            for rest in comps(r + 1, left - v):
                yield (v,) + rest

    for xs in comps(0, 7):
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
            res["p6"] += w * (mk >= 6)
            res["p7"] += w * (mk == 7)
            res["p61"] += w * any(c in ("7", "6+1") for c in cls)
            if amounts:
                tot = sum(amounts[c] for c in cls if c)
                res["sum"] += w * tot
                res["ge_stake"] += w * (tot >= stake)
                res["ge_prag"] += w * (tot >= prag)
    return res


def pair_formula(m, k):
    """Broj izvlacenja u kojima obje kombinacije (m zajednickih) imaju >= k pogodaka."""
    tot = 0
    for c in range(m + 1):
        for a in range(8 - m):
            for b in range(8 - m):
                r = 7 - c - a - b
                if 0 <= r <= 21 + m and c + a >= k and c + b >= k:
                    tot += comb(m, c) * comb(7 - m, a) * comb(7 - m, b) * comb(21 + m, r)
    return tot


def rand_combo():
    return L.to_mask(RNG.sample(range(1, 36), 7))


def near(t, keep):
    """Kombinacija koja s t dijeli tocno keep brojeva."""
    inside = RNG.sample(L.from_mask(t), keep)
    outside = RNG.sample([x for x in range(1, 36) if not (t >> (x - 1)) & 1], 7 - keep)
    return L.to_mask(inside + outside)


# ----------------------------------------------------------------------------- testovi
def test_eval(binary):
    print("\n== Faza 1: evaluator")
    t = L.to_mask([1, 5, 9, 14, 22, 30, 35])
    st = L.eval_sets(binary, [[t]])[0]
    cls = {}
    for c in L.CLASSES:
        unit = {k: int(k == c) for k in L.CLASSES}
        cls[c] = L.eval_sets(binary, [[t]], unit, 1, 1, detail=False)[0]["sum"]
    exp = L.SINGLE_EXPECTED
    got = {"bilo koji dobitak": st["any"] / 28, "4+": st["p4"] / 28, "5+": st["p5"] / 28, "6+": st["p6"] / 28,
           "6+1": cls["6+1"] / 28, "3+1": cls["3+1"] / 28, "0+1": cls["0+1"] / 28}
    for k in exp:
        ok("jedna kombinacija: %s = %s" % (k, L.fmt_int(exp[k])), got[k] == exp[k], "dobiveno %s" % got[k])
    ok("postoci 7,7504 % / 1,8261 % / 0,12098 %",
       (L.fmt_pct(Fraction(st["any"], L.NOUT)), L.fmt_pct(Fraction(st["p4"], L.NOUT)),
        L.fmt_pct(Fraction(st["p5"], L.NOUT))) == ("7,7504 %", "1,8261 %", "0,12098 %"))
    H = [comb(7, k) * comb(28, 7 - k) for k in range(8)]
    ok("raspodjela pogodaka = C(7,k)*C(28,7-k)", st["H"] == H, str(st["H"]))
    exp_cls = {"7": 28, "6+1": H[6], "6": H[6] * 27, "5+1": H[5] * 2, "5": H[5] * 26, "4+1": H[4] * 3,
               "4": H[4] * 25, "3+1": H[3] * 4, "0+1": H[0] * 7}
    ok("ishodi po razredima (u 188.286.560)", cls == exp_cls,
       ", ".join("%s %s" % (c, L.fmt_int(cls[c])) for c in L.CLASSES))
    ok("zbroj razreda = bilo koji dobitak", sum(cls.values()) == st["any"])
    SUMMARY.append("Jedna kombinacija (od 6.724.520 glavnih izvlacenja): bilo koji %s (%s), 4+ %s (%s), 5+ %s (%s), "
                   "6+ %s, 6+1 %s, 3+1 %s, 0+1 %s" % (
                       L.fmt_int(st["any"] // 28), L.fmt_pct(Fraction(st["any"], L.NOUT)), L.fmt_int(st["p4"] // 28),
                       L.fmt_pct(Fraction(st["p4"], L.NOUT)), L.fmt_int(st["p5"] // 28),
                       L.fmt_pct(Fraction(st["p5"], L.NOUT)), L.fmt_int(st["p6"] // 28),
                       L.fmt_int(cls["6+1"] // 28), L.fmt_int(cls["3+1"] // 28), L.fmt_int(cls["0+1"] // 28)))
    SUMMARY.append("Ishodi po razredima (od 188.286.560): " + ", ".join("%s %s" % (c, L.fmt_int(cls[c]))
                                                                      for c in L.CLASSES))

    # cinjenica 1
    combos = [[1, 2, 3, 4, 5, 6, 7], [29, 30, 31, 32, 33, 34, 35], [1, 3, 5, 7, 9, 11, 13]] + \
             [L.from_mask(rand_combo()) for _ in range(5)]
    res = L.eval_sets(binary, [[L.to_mask(c)] for c in combos])
    key = lambda r: (r["any"], r["p4"], r["p5"], r["p6"], r["p61"], r["p7"], tuple(r["H"]))
    ok("cinjenica 1: %d razlicitih kombinacija ima identicne brojeve" % len(combos),
       all(key(r) == key(st) for r in res))

    # neovisna provjera Vennovim prebrojavanjem (do 4 kombinacije, i s velikim preklapanjima)
    amounts = {c: RNG.randrange(0, 5000) for c in L.CLASSES}
    amounts["7"] = 10 ** 8
    cases = []
    for n in (1, 2, 3, 4):
        for _ in range(3):
            base = rand_combo()
            s = [base]
            while len(s) < n:
                m = near(RNG.choice(s), RNG.choice([0, 1, 2, 3, 4, 5, 6]))
                if m not in s:
                    s.append(m)
            cases.append(s)
    cases.append([L.to_mask([1, 2, 3, 4, 5, 6, 7]), L.to_mask([1, 2, 3, 4, 5, 6, 8]),
                  L.to_mask([1, 2, 3, 4, 5, 9, 10]), L.to_mask([1, 2, 3, 11, 12, 13, 14])])
    stake, prag = 300, 20000
    cres = L.eval_sets(binary, cases, amounts, stake, prag)
    keys = ("any", "p4", "p5", "p6", "p61", "p7", "ge_stake", "ge_prag", "sum")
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
        nums = RNG.sample(range(1, 36), 8)
        outs.append((L.to_mask(nums[:7]), nums[7]))
    for t in tickets[:2]:
        outs.append((t, RNG.choice([x for x in range(1, 36) if not (t >> (x - 1)) & 1])))
        n6 = near(t, 6)
        missing = [x for x in L.from_mask(t) if not (n6 >> (x - 1)) & 1][0]
        outs.append((n6, missing))
    cc = L.classify_c(binary, tickets, outs)
    py = [[L.classify(t, d, b) for t in tickets] for d, b in outs]
    ok("razredi: C classify = Python classify (%d ishoda x %d kombinacija)" % (len(outs), len(tickets)), cc == py)

    # vrijeme punog prolaza
    big = L.random_set(100, [])
    t0 = time.time()
    r100 = L.eval_sets(binary, [big], amounts, 10000, 1000000)[0]
    dt = time.time() - t0
    ok("puni tocan prolaz (100 kombinacija, s iznosima) traje < 3 min", dt < 180, "%.2f s" % dt)
    SUMMARY.append("Puni tocan prolaz za 100 kombinacija s iznosima: %.2f s (C: %.2f s)" % (dt, r100["secs"]))


def test_facts(binary):
    print("\n== Cinjenice 2-4")
    tab = L.pairs_table(binary)
    f4 = {m: (pair_formula(m, 4), pair_formula(m, 5), pair_formula(m, 6)) for m in range(7)}
    ok("pairs (C) = kombinatorna formula za m = 0..6", tab == f4)
    ok("cinjenica 4: obje 5+ samo ako dijele >= 3 broja", all(tab[m][1] == 0 for m in range(3)) and tab[3][1] > 0)
    ok("cinjenica 4: obje 6+ samo ako dijele >= 5 brojeva", all(tab[m][2] == 0 for m in range(5)) and tab[5][2] > 0)
    SUMMARY.append("Parovi s m zajednickih, izvlacenja s obje >=4/>=5/>=6: " +
                   "; ".join("m=%d: %s/%s/%s" % (m, L.fmt_int(tab[m][0]), L.fmt_int(tab[m][1]), L.fmt_int(tab[m][2]))
                             for m in range(7)))
    # 6+1 ili bolje: dvije kombinacije istodobno samo ako dijele >= 5 => s <= 4 zajednicka zbroj je tocan
    single = 224
    sets = []
    for n in (5, 30):
        s = [rand_combo()]
        while len(s) < n:
            m = rand_combo()
            if all(L.popcount(m & x) <= 4 for x in s):
                s.append(m)
        sets.append(s)
    sets.append([L.to_mask([1, 2, 3, 4, 5, 6, 7]), L.to_mask([1, 2, 3, 4, 5, 8, 9])])     # dijele 5
    sets.append([L.to_mask([1, 2, 3, 4, 5, 6, 7]), L.to_mask([1, 2, 3, 4, 5, 6, 8])])     # dijele 6
    res = L.eval_sets(binary, sets)
    ok("6+1 ili bolje = N*224 (na granici) kad nijedan par ne dijeli vise od 4 broja",
       all(r["p61"] == r["n"] * single for r in res[:2]))
    ok("par koji dijeli 5: obje 6+ moguce (%d izvlacenja), 6+1 ili bolje i dalje 2*224" % tab[5][2],
       res[2]["p6"] < 2 * 5516 and res[2]["p61"] == 2 * single)
    ok("par koji dijeli 6: 6+1 ili bolje ispod granice", res[3]["p61"] < 2 * single,
       "%d < %d" % (res[3]["p61"], 2 * single))
    # cinjenica 2 i 3 na slucajnim skupovima razlicitih velicina
    amounts = {c: RNG.randrange(1, 10 ** 6) for c in L.CLASSES}
    one = L.eval_sets(binary, [[rand_combo()]], amounts, 100, 10 ** 5)[0]
    rs = [L.random_set(n, []) for n in (2, 7, 25, 60)]
    rr = L.eval_sets(binary, rs, amounts, 100, 10 ** 5)
    ok("cinjenica 2: P(7) = N/6.724.520 (N = 2, 7, 25, 60)", all(r["p7"] == 28 * r["n"] for r in rr))
    ok("cinjenica 3: zbroj dobitaka = N x zbroj jedne (ocekivani povrat po euru ne ovisi o izboru)",
       all(r["sum"] == r["n"] * one["sum"] for r in rr))
    ok("cinjenica 3: raspodjela pogodaka = N x raspodjela jedne", all(r["H"] == [r["n"] * h for h in one["H"]]
                                                                       for r in rr))


def test_init_sa(binary):
    print("\n== Pocetni skup, SA i pravila (Faza 2, 3)")
    for n in (1, 4, 7, 13, 50):
        out = L.run_sa(binary, n, [], True, 3, [L.new_seed() for _ in range(2)], mode="init")
        good = True
        for info, s in out:
            use = [sum((m >> v) & 1 for m in s) for v in range(L.NN)]
            q = Fraction(7 * n, 35)
            good &= info["fail"] == 0 and all(abs(u - q) <= 1 for u in use) and not L.rule_violations(s, [], True, 3)
            good &= len(set(s)) == n
        ok("pocetni skup N=%d: svaki broj N*7/35 puta (+-1), pravila zadovoljena" % n, good)
    played = [L.to_mask([1, 5, 9, 14, 22, 30, 35]), L.to_mask([2, 6, 11, 17, 23, 28, 33]),
              L.to_mask([3, 4, 12, 19, 26, 31, 34])]
    for nos, mc in ((True, 3), (False, 3), (True, 6), (True, 2)):
        out = L.run_sa(binary, 9, played, nos, mc, [L.new_seed() for _ in range(4)], steps=300)
        good = all(i["fail"] == 0 and i["check"] == 1 for i, _ in out)
        good &= all(not L.rule_violations(s, played, nos, mc) for _, s in out)
        ok("SA N=9 s 3 uplacene (BEZ_SUSJEDNIH=%s, MAX_ZAJEDNICKIH=%d): pravila i prema played.txt, "
           "samoprovjera brojaca" % (nos, mc), good)
    # rule_violations prepoznaje krsenja
    a, b = L.to_mask([1, 3, 5, 7, 9, 11, 13]), L.to_mask([1, 3, 5, 7, 20, 22, 24])
    ok("provjera pravila: susjedni, zajednicki, duplikat",
       L.rule_violations([L.to_mask([1, 2, 5, 9, 14, 22, 30])], [], True, 3) and
       L.rule_violations([a, b], [], True, 3) and not L.rule_violations([a, b], [], True, 4) and
       L.rule_violations([a], [a], True, 6))
    # SA s vise koraka: rezultat >= prosjek slucajnih i na granici za 5+ (N=10)
    out = L.run_sa(binary, 10, [], True, 3, [L.new_seed() for _ in range(4)], steps=500)
    st = L.eval_sets(binary, [s for _, s in out])
    rs = L.eval_sets(binary, [L.random_set(10, []) for _ in range(20)])
    best5 = max(r["p5"] for r in st)
    ok("SA N=10: P(5+) na granici 10 x 227.780", best5 == 10 * 227_780, L.fmt_int(best5))
    ok("SA N=10: P(4+) iznad prosjeka slucajnih", min(r["p4"] for r in st) * 20 > sum(r["p4"] for r in rs))


def test_select():
    print("\n== Leksikografski izbor")
    tol_out = L.NOUT // 1_000_000        # 188 ishoda < 0,0001 pp
    cands = [({"p5": 1000, "p4": 5000, "any": 1}, "a"), ({"p5": 1000 - tol_out, "p4": 5500, "any": 1}, "b"),
             ({"p5": 1000 - tol_out - 1, "p4": 9999, "any": 999}, "c"), ({"p5": 1000, "p4": 5500, "any": 0}, "d")]
    picked, ties = L.lexi_select(cands, chooser=lambda pool: sorted(p[1] for p in pool))
    ok("izbor: 5+ s toleransom 0,0001 pp, zatim 4+, zatim bilo koji", picked == ["b", "d"] and ties == 2,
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
        ok("prizes.csv predlozak: prazni iznosi => preskace se", a is None and msgs)
        p.write_text("razred;iznos_eur\n7;1.000.000,00\n6+1;12.345,67\n6;1500\n5+1;300\n5;40,5\n4+1;15\n4;4\n"
                     "3+1;2\n0+1;1\n", encoding="utf-8")
        a, _ = L.load_prizes(p)
        ok("prizes.csv s ';' i decimalnim zarezom", a and a["7"] == 100_000_000 and a["6+1"] == 1_234_567 and
           a["5"] == 4050)
        p.write_text("razred,iznos_eur\n7,\"1.000.000,00\"\n6+1,5,50\n6,1\n5+1,1\n5,1\n4+1,1\n4,1\n3+1,1\n0+1,1\n",
                     encoding="utf-8")
        a, _ = L.load_prizes(p)
        ok("prizes.csv s ',' i nenavodnim decimalnim zarezom (6+1,5,50)", a and a["6+1"] == 550)
        pl = Path(td) / "played.txt"
        pl.write_text("# komentar\n1 5 9 14 22 30 35\n\n2,6,11,17,23,28,33\n", encoding="utf-8")
        ok("played.txt: razmaci, zarezi, komentari", L.load_played(pl) == [L.to_mask([1, 5, 9, 14, 22, 30, 35]),
                                                                          L.to_mask([2, 6, 11, 17, 23, 28, 33])])
        bad_ok = True
        for line in ("1 2 3 4 5 6", "1 2 3 4 5 6 36", "1 1 2 3 4 5 6", "a b c d e f g"):
            pl.write_text(line + "\n", encoding="utf-8")
            try:
                L.load_played(pl)
                bad_ok = False
            except L.InputError:
                pass
        ok("played.txt: neispravni retci se odbijaju", bad_ok)
        h = Path(td) / "history.csv"
        h.write_text("datum,b1,b2,b3,b4,b5,b6,b7,dopunski\n12.12.2026,3,8,15,21,27,30,34,11\n"
                     "2026-12-09,1,2,10,17,23,31,35,5\nlos,1,2,3\n", encoding="utf-8")
        draws, skipped = L.load_history(h)
        ok("history.csv: datum se preskace, los redak odbacuje", len(draws) == 2 and skipped == 1 and
           draws[0] == (L.to_mask([3, 8, 15, 21, 27, 30, 34]), 11))


def test_xlsx():
    print("\n== xlsx")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "k.xlsx"
        combos = L.random_set(6, [])
        rows = [[i + 1] + L.from_mask(m) + [3, "NE"] for i, m in enumerate(combos)]
        L.write_xlsx(p, "kombinacije", L.XLSX_HEADERS, rows)
        back = L.read_xlsx(p, "kombinacije")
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


def run_l7(d, timeout=900):
    p = subprocess.run([sys.executable, str(HERE / "l7.py"), "--dir", str(d)], capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def write_cfg(d, n, budget, extra=""):
    text = L.CONFIG_TEMPLATE.replace("N = None   ", "N = %s   " % n).replace("BUDZET_EUR = None   ",
                                                                             "BUDZET_EUR = %s   " % budget)
    (d / "config.py").write_text(text + extra, encoding="utf-8")


def test_program():
    print("\n== l7.py: config, budzet, predlosci, cijeli tok (privremeni direktorij)")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        code, out = run_l7(d)
        ok("bez config.py: predlosci config.py/prizes.csv/played.txt, ispis sto upisati, stop",
           code == 2 and all((d / f).exists() for f in ("config.py", "prizes.csv", "played.txt")) and
           "NIJE POKRENUTO" in out.splitlines()[0] and "N = " in out and "BUDZET_EUR" in out and
           not (d / "kombinacije.xlsx").exists())
        before = (d / "config.py").read_text(encoding="utf-8")
        code, out = run_l7(d)
        ok("config.py bez N i BUDZET_EUR: ne prepisuje se, stop", code == 2 and
           (d / "config.py").read_text(encoding="utf-8") == before)
        (d / "config.py").write_text(before.replace("N = None", "N = __"), encoding="utf-8")
        code, out = run_l7(d)
        ok("N = __ smatra se neupisanim", code == 2 and "nisu upisani N i BUDZET_EUR" in out)
        write_cfg(d, 5, 4)
        code, out = run_l7(d)
        ok("budzet: 5 x 1,00 > 4,00 => stop, nista nije generirano", code == 3 and "budzet premasen" in out and
           not (d / "kombinacije.xlsx").exists() and not (d / "report.md").exists())
        write_cfg(d, 5, 2, "CIJENA = 0.5\n")
        code, out = run_l7(d)
        ok("budzet s CIJENA = 0.5: 5 x 0,50 > 2,00 => stop", code == 3)
        write_cfg(d, 5, 10, "MAX_ZAJEDNICKIH = 9\n")
        code, out = run_l7(d)
        ok("neispravan MAX_ZAJEDNICKIH => stop", code == 2 and "MAX_ZAJEDNICKIH" in out)
        write_cfg(d, 3, 3)
        (d / "played.txt").write_text("1 2 3 4 5 6\n", encoding="utf-8")
        code, out = run_l7(d)
        ok("neispravan played.txt => stop", code == 2 and "played.txt" in out)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        write_cfg(d, 3, 3)
        played = [L.to_mask([1, 5, 9, 14, 22, 30, 35])]
        (d / "played.txt").write_text("1 5 9 14 22 30 35\n", encoding="utf-8")
        (d / "prizes.csv").write_text("razred,iznos_eur\n7,\"2.000.000,00\"\n6+1,\"30.000,00\"\n6,\"2.000,00\"\n"
                                      "5+1,\"300,00\"\n5,\"50,00\"\n4+1,\"15,00\"\n4,\"5,00\"\n3+1,\"2,00\"\n"
                                      "0+1,\"1,00\"\n", encoding="utf-8")
        (d / "history.csv").write_text("datum,b1,b2,b3,b4,b5,b6,b7,dopunski\n12.12.2026,3,8,15,21,27,30,34,11\n"
                                       "09.12.2026,1,2,10,17,23,31,35,5\n", encoding="utf-8")
        t0 = time.time()
        code, out = run_l7(d)
        dt = time.time() - t0
        good = ok("cijeli tok N=3 (s played, prizes, history): izlazni kod 0", code == 0, "%.0f s" % dt)
        if not good:
            print(out)
            return
        combos = L.read_combinations_xlsx(d / "kombinacije.xlsx")
        rows = L.read_xlsx(d / "kombinacije.xlsx", "kombinacije")
        ok("kombinacije.xlsx: 3 retka, B1-B7 uzlazno, pravila (i prema played.txt)",
           len(combos) == 3 and all(r[1:8] == sorted(r[1:8]) for r in rows[1:]) and
           not L.rule_violations(combos, played, True, 3))
        mc = L.max_common(combos, played)
        ok("kombinacije.xlsx: max_zajednickih i susjedni (DA/NE) tocni",
           [r[8] for r in rows[1:]] == mc and all(r[9] == ("DA" if L.has_consecutive(m) else "NE")
                                                 for r, m in zip(rows[1:], combos)))
        rep = (d / "report.md").read_text(encoding="utf-8")
        ok("report.md: najvise jedna stranica, code blok, tablica, ulog i ocekivani gubitak, napomena o procjeni",
           len(rep.splitlines()) <= 60 and rep.count("```") == 2 and "| P(5+) |" in rep and
           "očekivani gubitak" in rep and "procjene" in rep and "parimutuel" in rep and "Backtest" in rep)
        ok("report.md: P(7) kao 1 : X (N=3: 1 : 2.241.507)", "1 : 2.241.507" in rep)
        cl = [l for l in out.splitlines() if "P(5+)" in l and "skup" in l]
        ok("ispis: 5+ na gornjoj granici 3 x 227.780 = 683.340", cl and "683.340" in cl[0])
        # check.py nad istim direktorijem
        draw_nums = L.from_mask(combos[0])[:5] + [x for x in range(1, 36) if not (combos[0] >> (x - 1)) & 1][:2]
        bonus = [x for x in range(1, 36) if x not in draw_nums][0]
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = check.report(d, L.to_mask(draw_nums), bonus)
        rows_by = {(r[0], r[1]): r for r in res["rows"]}
        first = rows_by[("kombinacije.xlsx", 1)]
        exp_prize = {"7": 200_000_000, "6+1": 3_000_000, "6": 200_000, "5+1": 30_000, "5": 5000, "4+1": 1500,
                     "4": 500, "3+1": 200, "0+1": 100}
        exp_total = sum(exp_prize[c] for c in (L.classify(t, L.to_mask(draw_nums), bonus) for t in played + combos)
                        if c)
        ok("check.py: pogoci, razred i ukupni dobitak za played.txt i novi skup",
           first[3] == 5 and first[5] in ("5", "5+1") and res["total"] == exp_total and
           len(res["rows"]) == 4 and "played.txt (1)" in buf.getvalue(), "ukupno %s" % L.fmt_eur(
               L.Decimal(exp_total) / 100))
        p = subprocess.run([sys.executable, str(HERE / "check.py"), "1", "2", "3", "4", "5", "6", "7", "7", "--dir",
                            str(d)], capture_output=True, text=True)
        ok("check.py: dopunski medu izvucenima se odbija", p.returncode == 2)
        SUMMARY.append("Cijeli tok l7.py s privremenom konfiguracijom (N=3, temp direktorij): %.0f s" % dt)
        # bez prizes.csv: predlozak, nastavak, preskace iznose
        (d / "prizes.csv").unlink()
        (d / "history.csv").unlink()
        code, out = run_l7(d)
        rep = (d / "report.md").read_text(encoding="utf-8")
        ok("bez prizes.csv: predlozak s praznim iznosima, nastavlja, preskace sve sto ovisi o iznosima",
           code == 0 and (d / "prizes.csv").read_text(encoding="utf-8") == L.PRIZES_TEMPLATE and
           "nije izračunato" in rep and "P(povrat >= ulog)" not in out)


def test_backtest(binary):
    """history.csv s datumima, backtest.py (brojanje, ocekivanja, novac, ne mijenja kombinacije)
    i fetch_history.py (citanje stranica izvora, odvajanje igre 7/39, izbacivanje neispravnih zapisa)."""
    import backtest
    import fetch_history as FH
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "history.csv").write_text(
            "datum,b1,b2,b3,b4,b5,b6,b7,dopunski\n"
            "2020-01-01,1,2,3,4,5,6,7,8\n"        # 7
            "2020-01-04,1,2,3,4,5,6,9,7\n"        # 6+1 (dopunski 7 je na listicu)
            "2020-01-08,1,2,3,4,5,6,9,10\n"       # 6
            "2020-01-11,1,2,3,8,9,10,11,4\n"      # 3+1
            "2020-01-15,8,9,10,11,12,13,14,1\n"   # 0+1
            "2020-01-18,8,9,10,11,12,13,14,20\n"  # nista
            "2020-01-22,1,2,3,4,5,6,36,8\n"       # broj 36: preskace se
            "2020-01-25,1,2,3,4,5,6,7,7\n",       # dopunski medu izvucenima: preskace se
            encoding="utf-8")
        rows, skipped = L.load_history_rows(d / "history.csv")
        plain, skipped2 = L.load_history(d / "history.csv")
        ok("history.csv s datumom: 6 izvlacenja, 2 neispravna preskocena, oznaka = datum",
           len(rows) == 6 and skipped == 2 and rows[0][0] == "2020-01-01" and
           plain == [(m, b) for _, m, b in rows] and skipped2 == 2)
        t = L.to_mask(range(1, 8))
        r = backtest.run_backtest(rows, [t])
        ok("backtest: razredi 7 / 6+1 / 6 / 3+1 / 0+1 tocno prebrojani",
           [r["per_class"][c] for c in L.CLASSES] == [1, 1, 1, 0, 0, 0, 0, 1, 1] and r["any"] == 5 and
           r["p6"] == 3 and r["p61"] == 2 and r["p7"] == 1 and r["best_in_draw"][None] == 1 and
           r["hits"][0][1] == "2020-01-01")
        per = backtest.class_outcomes_per_ticket()
        single = L.eval_sets(binary, [[t]], detail=False)[0]
        ok("backtest: ishodi po razredu za jednu kombinaciju (zbroj = C evaluator, 14.593.040)",
           sum(per.values()) == single["any"] == 14_593_040 and per["7"] == 28 and per["6+1"] == 196 and
           per["0+1"] == 8_288_280)
        pay = {"2020-01-08": {c: (0, 0) for c in L.CLASSES}, "2020-01-11": {c: (5, 100) for c in L.CLASSES}}
        pay["2020-01-08"]["6"] = (3, 150_000)
        won, pdraws, unk = backtest.money_backtest(rows, [t], pay)
        ok("backtest: novac po objavljenoj isplati, razred bez dobitnika ide u nepoznato",
           won == 150_000 + 100 and pdraws == 2 and unk == [])
        pay["2020-01-11"]["3+1"] = (0, 0)
        ok("backtest: dobitak u razredu bez objavljenog iznosa se ne izmislja",
           backtest.money_backtest(rows, [t], pay)[2] == [("2020-01-11", "3+1")])
        combos = [L.to_mask([1, 3, 5, 7, 9, 11, 13]), L.to_mask([2, 4, 6, 8, 10, 12, 14])]
        L.write_xlsx(d / "kombinacije.xlsx", "kombinacije", L.XLSX_HEADERS,
                     [[i + 1] + L.from_mask(m) + [0, "NE"] for i, m in enumerate(combos)])
        before = (d / "kombinacije.xlsx").read_bytes()
        with open(d / "payouts.csv", "w", encoding="utf-8") as fh:
            fh.write("datum,razred,dobitnika,isplata_eur\n")
            for c in L.CLASSES:
                fh.write("2020-01-11,%s,4,2.50\n" % c)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = backtest.main(["--dir", str(d), "--random", "3"])
        md = (d / "backtest.md").read_text(encoding="utf-8")
        ok("backtest.py: radi, napomena da prosla izvlacenja ne predvidaju buduca, kombinacije nepromijenjene",
           code == 0 and "Prošla izvlačenja ne predviđaju buduća" in md and "Izvlačenja: **6**" in md and
           (d / "kombinacije.xlsx").read_bytes() == before and "Uloženo 2,00 EUR" in md)

        # fetch_history: sinteticke stranice u formatu izvora
        def li(nums, bon=None):
            s = "".join("<li>%d" % x for x in nums)
            return s + ('<li class="dbx"> <li>%d' % bon if bon is not None else "")

        def row(day, no, nums, bon=None):
            return ("<tr class='cy'><td class='cx'>Loto 7  &nbsp; %s  (%d) &nbsp; <a href='x'>Winners</a></tr>"
                    "<TR><TD class='c1'><ul class='displayball'>%s</ul></tr>" % (day, no, li(nums, bon)))
        cache = d / "cache"
        cache.mkdir()
        (cache / "m_2018-10.html").write_text(
            row("06.10.2018", 80, [2, 3, 18, 21, 32, 36, 39]) + row("10.10.2018", 81, [1, 4, 16, 17, 28, 30, 31]) +
            row("13.10.2018", 82, [1, 15, 16, 19, 24, 29, 32], 14) + row("17.10.2018", 83, [7, 13, 17], 30),
            encoding="utf-8")
        (cache / "m_2018-11.html").write_text(row("03.11.2018", 88, [13, 14, 15, 27, 31, 33, 35], 17),
                                              encoding="utf-8")
        page = ("<title>Loto 7 13.10.2018 - Croatia</title>" +
                " ".join("Match %s %s %s €" % (c, "1.234" if c == "0+1" else "2", "1.769,30") for c in L.CLASSES))
        (cache / "w_2018-10-13.html").write_text(page, encoding="utf-8")
        (cache / "w_2018-11-03.html").write_text(page, encoding="utf-8")   # stranica za drugi datum
        (cache / "m_2018-12.html").write_text(row("01.12.2018", 96, [3, 10, 12, 15, 21, 26, 34], 35),
                                              encoding="utf-8")
        (cache / "w_2018-12-01.html").write_text(   # prazan zapis izvora: 0 dobitnika i u razredu 0+1
            "<title>Loto 7 01.12.2018</title>" + " ".join("Match %s 0 0,00 €" % c for c in L.CLASSES),
            encoding="utf-8")
        out_csv = d / "h.csv"
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = FH.main(["--offline", "--cache", str(cache), "--out", str(out_csv),
                            "--payouts", str(d / "p.csv")])
        lines = out_csv.read_text(encoding="utf-8").splitlines()
        plines = (d / "p.csv").read_text(encoding="utf-8").splitlines()
        ok("fetch_history: 7/39 do zadnjeg broja > 35 izostavljena (i 10.10. bez broja > 35), neispravan zapis izbacen",
           code == 0 and lines[1:] == ["2018-10-13,1,15,16,19,24,29,32,14", "2018-11-03,13,14,15,27,31,33,35,17",
                                       "2018-12-01,3,10,12,15,21,26,34,35"]
           and "izbaceno 2018-10-17" in buf.getvalue(), " | ".join(lines[1:]))
        ok("fetch_history: isplate samo sa stranice za isti datum (tisuce s tockom, decimalni zarez), prazan zapis izbacen",
           len(plines) == 1 + 9 and "2018-10-13,0+1,1234,1769.30" in plines and
           "bez podataka: 2 (2018-11-03, 2018-12-01)" in buf.getvalue(), buf.getvalue().splitlines()[-1])


def test_history_tests():
    """history_tests.py: tocne raspodjele, ponderirani model, Holm, test unaprijed i cijeli tok."""
    import history_tests as HT
    pmf = HT.hyper_pmf()
    ok("history_tests: hipergeometrijska raspodjela (zbroj 1, ocekivanje 7/5, P(4+) = 122.795/6.724.520)",
       sum(pmf) == 1 and sum(k * p for k, p in enumerate(pmf)) == Fraction(7, 5) and
       sum(pmf[4:]) == Fraction(122_795, 6_724_520))
    incl, six = HT.weighted_hits(1.0)
    w = HT.solve_w(0.25, 0)
    ok("history_tests: ponderirani model s w = 1 je posteno izvlacenje (20 %, P(6+) = 197/6.724.520), w raste",
       abs(incl - 0.2) < 1e-12 and abs(six - 197 / 6_724_520) < 1e-15 and w > 1 and
       abs(HT.weighted_hits(w)[0] - 0.25) < 1e-9 and HT.weighted_hits(2 * w)[1] > HT.weighted_hits(w)[1])
    adj = HT.holm([0.01, 0.04, 0.03])
    ok("history_tests: Holmova korekcija", all(abs(x - y) < 1e-12 for x, y in zip(adj, [0.03, 0.06, 0.06])))
    a = list(range(7))
    x1, x2, x3, ov, cnt, bc = HT.stats_of([(a, 7), (a, 8), (list(range(7, 14)), 0)])
    ok("history_tests: statistike (frekvencije, dopunski, preklapanje uzastopnih)",
       cnt[:14] == [2] * 7 + [1] * 7 and bc[7] == 1 and bc[8] == 1 and bc[0] == 1 and ov == 7 + 0)
    wf = HT.walk_forward([(a, 7), (a, 8), (a, 9)], start=1, window=1)
    ok("history_tests: test unaprijed koristi samo ranija izvlacenja",
       wf["vruci (sva ranija)"] == [14, 2, 2] and wf["vruci (zadnjih 1)"] == [14, 2, 2])
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        lines = ["datum,b1,b2,b3,b4,b5,b6,b7,dopunski"]
        for i in range(130):
            s = RNG.sample(range(1, 36), 8)
            lines.append("2020-%03d,%s" % (i, ",".join(str(x) for x in sorted(s[:7]) + [s[7]])))
        (d / "history.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = HT.main(["--dir", str(d), "--sims", "30", "--n", "122"])
        md = (d / "analiza.md").read_text(encoding="utf-8")
        ok("history_tests.py: cijeli tok (130 slucajnih izvlacenja, 30 simulacija), napomena i granica P(6+)",
           code == 0 and "Prošla izvlačenja ne predviđaju buduća" in md and "0,35741 %" in md)


def main():
    t0 = time.time()
    binary = L.ensure_binary()
    test_eval(binary)
    test_facts(binary)
    test_init_sa(binary)
    test_select()
    test_inputs()
    test_xlsx()
    test_program()
    test_backtest(binary)
    test_history_tests()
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
