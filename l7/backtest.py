#!/usr/bin/env python3
"""backtest.py - informativni backtest GOTOVIH kombinacija (kombinacije.xlsx) na proslim izvlacenjima.

Pokretanje:  python3 backtest.py [--dir D] [--history history.csv] [--random 20] [--out backtest.md]

Kombinacije se ne mijenjaju i ne biraju ponovno. Prosla izvlacenja ne predvidaju buduca:
svih 188.286.560 ishoda je u svakom izvlacenju jednako vjerojatno, pa je backtest samo opis
proslosti. Usporedba: (1) tocno ocekivanje za ovaj skup (C evaluator, preko svih ishoda) i
(2) prosjek --random slucajnih skupova iste velicine (secrets) na istim izvlacenjima.
"""
import argparse
import math
import secrets
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import l7lib as L

# razredi od najboljeg prema najslabijem (isti redoslijed kao L.CLASSES)
RANK = {c: i for i, c in enumerate(L.CLASSES)}
DISCLAIMER = ("Prošla izvlačenja ne predviđaju buduća: u svakom izvlačenju svih 188.286.560 ishoda "
              "jednako je vjerojatno, bez obzira na to što je ranije izvučeno. Ovaj backtest samo opisuje "
              "prošlost, ne utječe na izbor kombinacija i kombinacije nisu mijenjane.")


def class_outcomes_per_ticket():
    """Broj ishoda (od 188.286.560) u kojima jedna kombinacija osvaja pojedini razred."""
    out = {}
    for k in range(8):
        main = math.comb(7, k) * math.comb(L.NN - 7, 7 - k)   # glavnih izvlacenja s k pogodaka
        with_b = main * (7 - k)                              # dopunski medu 7-k nepogodenih brojeva listica
        without_b = main * (L.NBON - (7 - k))
        if k == 7:
            out["7"] = main * L.NBON
        elif k in (4, 5, 6):
            out["%d+1" % k] = with_b
            out[str(k)] = without_b
        elif k == 3:
            out["3+1"] = with_b
        elif k == 0:
            out["0+1"] = with_b
    return out


def run_backtest(rows, combos):
    """rows: lista (oznaka, maska, dopunski). Vraca rjecnik s brojevima i najboljim rezultatima."""
    per_class = {c: 0 for c in L.CLASSES}
    best_in_draw = {c: 0 for c in L.CLASSES}
    best_in_draw[None] = 0
    ge = {k: 0 for k in (4, 5, 6, 7)}
    any_w = 0
    p61 = 0
    hits = []            # (rang, oznaka, indeks kombinacije, razred)
    for label, d, b in rows:
        best = None
        maxk = 0
        for i, t in enumerate(combos):
            c = L.classify(t, d, b)
            k = L.popcount(t & d)
            maxk = max(maxk, k)
            if c is None:
                continue
            per_class[c] += 1
            if best is None or RANK[c] < RANK[best]:
                best = c
            if RANK[c] <= RANK["5"]:
                hits.append((RANK[c], label, i, c))
        best_in_draw[best] += 1
        any_w += best is not None
        p61 += best is not None and RANK[best] <= RANK["6+1"]
        for k in ge:
            ge[k] += maxk >= k
    hits.sort(key=lambda h: (h[0], h[1]))
    return {"draws": len(rows), "any": any_w, "p4": ge[4], "p5": ge[5], "p6": ge[6], "p61": p61,
            "p7": ge[7], "per_class": per_class, "best_in_draw": best_in_draw, "hits": hits}


def money_total(per_class, amounts):
    return sum(per_class[c] * amounts[c] for c in L.CLASSES)


def load_payouts(path):
    """payouts.csv (datum,razred,dobitnika,isplata_eur) -> {datum: {razred: (dobitnika, centi)}}.
    Uzimaju se samo izvlacenja sa svih 9 razreda i s dobitnicima u razredima 4, 3+1 i 0+1."""
    import csv
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                c = L._norm_class(r["razred"])
                cents = L.euro_cents(L.parse_amount(r["isplata_eur"]))
                out.setdefault(r["datum"].strip(), {})[c] = (int(r["dobitnika"]), cents)
            except (KeyError, ValueError, TypeError):
                continue
    # razredi 4, 3+1 i 0+1 imaju u svakom stvarnom izvlacenju tisuce dobitnika; 0 = prazan zapis
    return {d: v for d, v in out.items()
            if set(v) == set(L.CLASSES) and all(v[c][0] > 0 for c in ("4", "3+1", "0+1"))}


def money_backtest(rows, combos, pay):
    """Dobitak po objavljenoj isplati po dobitniku u izvlacenjima koja imaju podatke o isplatama.
    Razred u kojem nitko nije dobio nema objavljen iznos: takvi dobici se broje posebno."""
    won, draws, unknown = 0, 0, []
    for label, d, b in rows:
        p = pay.get(label)
        if p is None:
            continue
        draws += 1
        for t in combos:
            c = L.classify(t, d, b)
            if c is None:
                continue
            n, cents = p[c]
            if n == 0:
                unknown.append((label, c))
            else:
                won += cents
    return won, draws, unknown


def fmt_num(x, dec=2):
    return L._fmt_dec(Fraction(x), dec)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Informativni backtest kombinacija iz kombinacije.xlsx")
    ap.add_argument("--dir", default=str(L.PROJECT_DIR))
    ap.add_argument("--history", default=None, help="zadano: DIR/history.csv")
    ap.add_argument("--random", type=int, default=20, help="broj slucajnih skupova za usporedbu")
    ap.add_argument("--out", default=None, help="zadano: DIR/backtest.md")
    ap.add_argument("--payouts", default=None, help="zadano: DIR/payouts.csv ako postoji")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    hist = Path(a.history) if a.history else d / "history.csv"
    outp = Path(a.out) if a.out else d / "backtest.md"
    payp = Path(a.payouts) if a.payouts else d / "payouts.csv"

    kx = d / "kombinacije.xlsx"
    if not kx.exists():
        print("Nema %s: prvo pokrenite l7.py." % kx)
        return 2
    if not hist.exists():
        print("Nema %s (redak: datum,b1,...,b7,dopunski)." % hist)
        return 2
    try:
        combos = L.read_combinations_xlsx(kx)
        rows, skipped = L.load_history_rows(hist)
    except L.InputError as e:
        print("Greska u ulazu:", e)
        return 2
    if not combos or not rows:
        print("Nema kombinacija ili izvlacenja za backtest.")
        return 2
    if len(set(combos)) != len(combos):
        print("kombinacije.xlsx sadrzi iste kombinacije vise puta.")
        return 2
    labels = [r[0] for r in rows]
    dup = len(labels) - len(set(labels)) if all(labels) else 0
    n, D = len(combos), len(rows)

    # tocne vjerojatnosti za ovaj skup (C evaluator); ako se ne moze pokrenuti, to se kaze prvo
    c_error = None
    try:
        binary = L.ensure_binary(quiet=True)
        st = L.eval_sets(binary, [combos], detail=False)[0]
        single = L.eval_sets(binary, [[combos[0]]], detail=False)[0]
    except L.EvalError as e:
        c_error = str(e)
        st = single = None
    per_ticket = class_outcomes_per_ticket()
    if single is not None and sum(per_ticket.values()) != single["any"]:
        print("GRESKA: zbroj razreda po kombinaciji (%d) != C evaluator (%d)" % (sum(per_ticket.values()), single["any"]))
        return 5

    ours = run_backtest(rows, combos)
    rng = secrets.SystemRandom()
    rand_sets = [L.random_set(n, [], rng) for _ in range(a.random)]
    rand = [run_backtest(rows, s) for s in rand_sets]
    pay = load_payouts(payp) if payp.exists() else {}
    price = Decimal("1.0")              # CIJENA iz config.py, ako je ispravno upisana
    cfgp = d / "config.py"
    if cfgp.exists():
        try:
            cfg, missing = L.load_config(cfgp)
            if not missing:
                price = Decimal(cfg["CIJENA"])
        except L.InputError:
            pass

    amounts = None
    pz = d / "prizes.csv"
    if pz.exists():
        try:
            amounts, _ = L.load_prizes(pz)
        except L.InputError:
            amounts = None

    out = []
    if c_error:
        out.append("C evaluator se ne može pokrenuti (%s), pa točna očekivanja nisu izračunata; "
                   "ostatak je samo prebrojavanje." % c_error)
        out.append("")
    first, last = (labels[0], labels[-1]) if labels[0] <= labels[-1] else (labels[-1], labels[0])
    out.append("# Backtest %d kombinacija iz kombinacije.xlsx" % n)
    out.append("")
    out.append("> " + DISCLAIMER)
    out.append("")
    out.append("Izvlačenja: **%s** (%s – %s), preskočeno neispravnih redaka: %d, duplikata datuma: %d. "
               "Ulog po izvlačenju %s, ukupno %s."
               % (L.fmt_int(D), first, last, skipped, dup, L.fmt_eur(n * price), L.fmt_eur(n * D * price)))
    out.append("")
    out.append("| Izvlačenja u kojima je skup imao | Ovaj skup | Očekivano (točno) | Prosjek %d slučajnih (min–max) |" % a.random)
    out.append("|---|---:|---:|---:|")
    for key, name in [("any", "bilo koji dobitak"), ("p4", "4+ pogotka"), ("p5", "5+ pogodaka"),
                      ("p6", "6+ pogodaka"), ("p61", "6+1 ili 7"), ("p7", "7 pogodaka")]:
        obs = ours[key]
        rv = [r[key] for r in rand]
        rcell = "%s (%d–%d)" % (fmt_num(Fraction(sum(rv), len(rv)), 1), min(rv), max(rv)) if rv else "–"
        if st is not None:
            p = Fraction(st[key], L.NOUT)
            mu = D * p
            sd = math.sqrt(float(mu * (1 - p)))
            z = (obs - float(mu)) / sd if sd > 0 else 0.0
            ecell = "%s ± %s (z = %s)" % (fmt_num(mu, 2), fmt_num(Fraction(sd).limit_denominator(10**6), 2),
                                         fmt_num(Fraction(z).limit_denominator(10**6), 2))
        else:
            ecell = "–"
        out.append("| %s | %s | %s | %s |" % (name, L.fmt_int(obs), ecell, rcell))
    out.append("")
    out.append("| Razred | Dobitnih kombinacija | Očekivano (točno) | Prosjek slučajnih |%s" % (" Iznos (prizes.csv) |" if amounts else ""))
    out.append("|---|---:|---:|---:|%s" % ("---:|" if amounts else ""))
    for c in L.CLASSES:
        mu = Fraction(D * n * per_ticket[c], L.NOUT)
        ravg = Fraction(sum(r["per_class"][c] for r in rand), len(rand)) if rand else None
        row = "| %s | %s | %s | %s |" % (c, L.fmt_int(ours["per_class"][c]), fmt_num(mu, 2),
                                         fmt_num(ravg, 1) if ravg is not None else "–")
        if amounts:
            row += " %s |" % L.fmt_eur(Decimal(ours["per_class"][c] * amounts[c]) / 100)
        out.append(row)
    tot_w = sum(ours["per_class"].values())
    out.append("| ukupno | %s | %s | %s |%s" % (
        L.fmt_int(tot_w), fmt_num(Fraction(D * n * sum(per_ticket.values()), L.NOUT), 2),
        fmt_num(Fraction(sum(sum(r["per_class"].values()) for r in rand), len(rand)), 1) if rand else "–",
        (" %s |" % L.fmt_eur(Decimal(money_total(ours["per_class"], amounts)) / 100)) if amounts else ""))
    out.append("")
    best = ours["hits"]
    if best:
        top = best[0][3]
        tops = [h for h in best if h[3] == top]
        out.append("Najbolji rezultat: **%s** – %d× (%s)." % (
            top, len(tops), "; ".join("%s kombinacija %d" % (h[1], h[2] + 1) for h in tops[:10])
            + ("; ..." if len(tops) > 10 else "")))
        rest = [h for h in best if h[3] != top]
        if rest:
            out.append("Ostali rezultati 5 i bolji: " + "; ".join(
                "%s – %s (kombinacija %d)" % (h[3], h[1], h[2] + 1) for h in rest[:12])
                + ("; ..." if len(rest) > 12 else "") + ".")
    else:
        out.append("Nijedna kombinacija nije imala 5 ili više pogodaka.")
    out.append("")
    if pay:
        won, pd, unk = money_backtest(rows, combos, pay)
        if pd:
            rm = [money_backtest(rows, s, pay) for s in rand_sets]
            pdates = sorted(lb for lb in labels if lb in pay)
            stake = n * pd * price
            wd = Decimal(won) / 100
            rw = [Decimal(x[0]) / 100 for x in rm]
            # tocno ocekivanje uz objavljene isplate (isto za svaki skup od n kombinacija); razred bez
            # dobitnika (npr. jackpot koji nitko nije osvojio) nema objavljen iznos i racuna se kao 0
            exp = Fraction(0)
            for lb in pdates:
                for c in L.CLASSES:
                    wn, cents = pay[lb][c]
                    if wn > 0:
                        exp += Fraction(n * per_ticket[c] * cents, L.NOUT)
            out.append("Novac – stvarne isplate po dobitniku (payouts.csv), samo izvlačenja za koja izvor ima isplate: "
                       "**%d** (%s – %s). Uloženo %s, dobiveno **%s** (povrat %s %%); točno očekivanje za bilo koji "
                       "skup od %d kombinacija %s (bez razreda koje nitko nije osvojio, pa je to donja granica); "
                       "prosjek %d slučajnih skupova %s (%s – %s)." % (
                           pd, pdates[0], pdates[-1], L.fmt_eur(stake), L.fmt_eur(wd),
                           L._fmt_dec(wd / stake * 100, 1), n, L.fmt_eur(Decimal(exp.numerator) / exp.denominator / 100),
                           len(rw), L.fmt_eur(sum(rw) / len(rw)) if rw else "–",
                           L.fmt_eur(min(rw)) if rw else "–", L.fmt_eur(max(rw)) if rw else "–"))
            out.append("Iznos je gornja procjena: u razredima s dijeljenim fondom vaš bi dobitni listić smanjio "
                       "isplatu po dobitniku." + (" Dobici bez objavljenog iznosa (nitko nije dobio taj razred): %s." %
                                                  ", ".join("%s %s" % u for u in unk) if unk else ""))
    if amounts:
        won = money_total(ours["per_class"], amounts)
        out.append("Procjena po prosječnim iznosima iz prizes.csv (ne stvarnim isplatama tih izvlačenja): "
                   "dobitak %s uz ulog %s." % (L.fmt_eur(Decimal(won) / 100), L.fmt_eur(n * D * price)))
    elif not pay:
        out.append("Iznosi nisu računati: prizes.csv nema upisane iznose (sve što ovisi o iznosima je preskočeno).")
    out.append("")
    out.append("z = (stvarno − očekivano) / standardna devijacija; izvlačenja su neovisna, pa je broj izvlačenja "
               "s događajem binomni. |z| < 2 znači da je rezultat u granicama slučajnosti.")
    text = "\n".join(out) + "\n"
    outp.write_text(text, encoding="utf-8")
    print(text)
    print("Zapisano: %s" % outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
