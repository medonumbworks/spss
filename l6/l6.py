#!/usr/bin/env python3
"""l6.py - N jednostavnih kombinacija Loto 6 (6 od 45 + dopunski) za izvlacenje u nedjelju 20.12.2026.

Pokretanje:  python3 l6.py            (ulazi i izlazi u direktoriju ovog programa)
             python3 l6.py --dir D    (ulazi i izlazi u direktoriju D)
Ulaz: config.py, played.txt, prizes.csv, history.csv (neobavezno), kandidati.txt (neobavezno: dodatni
      pocetni skupovi, npr. iz konstrukcija.py; natjecu se ravnopravno s pokretanjima SA).
Izlaz: kombinacije.xlsx, report.md.
Izlazni kodovi: 0 gotovo; 2 treba upisati/ispraviti ulaz; 3 budzet premasen;
                4 C evaluator se ne moze pokrenuti; 5 test ili provjera nije prosla.
"""
import argparse
import sys
import time
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import l6lib as L

TEST_COMBO = [1, 9, 17, 25, 33, 41]
FACT1_COMBOS = [[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45], [1, 3, 5, 7, 9, 11],
                [2, 8, 15, 23, 31, 44], TEST_COMBO]
CRIT = [("any", "P(bilo koji dobitak)"), ("p4", "P(4+)"), ("p5", "P(5+)"), ("p51", "P(5+1 ili bolje)"),
        ("p6", "P(6)")]
KEYS = tuple(k for k, _ in CRIT)
MAXC_FREE = L.KK - 1          # 5 = pravilo ne ogranicava (iste kombinacije su ionako zabranjene)
LIST_MAX = 200                # report.md navodi kombinacije do ovog N (inace samo kombinacije.xlsx): jedna stranica


def say(*a):
    print(*a, flush=True)


class Stop(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code
        self.msg = msg


# ----------------------------------------------------------------------------- Faza 1
def phase1(binary):
    """Testovi jedne kombinacije (moraju se tocno reproducirati) i cinjenica 1."""
    t = L.to_mask(TEST_COMBO)
    st = L.eval_sets(binary, [[t]])[0]
    cls = {}
    for c in L.CLASSES:
        unit = {k: (1 if k == c else 0) for k in L.CLASSES}
        cls[c] = L.eval_sets(binary, [[t]], unit, 1, 1, detail=False)[0]["sum"]
    got = {
        "bilo koji dobitak": Fraction(st["any"], L.NBON),
        "4+": Fraction(st["p4"], L.NBON),
        "5+": Fraction(st["p5"], L.NBON),
        "6": Fraction(cls["6"], L.NBON),
        "5+1": Fraction(cls["5+1"], L.NBON),
        "3": Fraction(cls["3"], L.NBON),
    }
    lines, ok = [], True
    for k, exp in L.SINGLE_EXPECTED.items():
        good = got[k] == exp
        ok &= good
        lines.append("  %-18s %12s / %s  (%s)  %s" % (k, L.fmt_int(got[k]) if got[k].denominator == 1 else str(got[k]),
                                                     L.fmt_int(L.NDRAWS), L.fmt_pct(Fraction(got[k], L.NDRAWS)),
                                                     "OK" if good else "NE ODGOVARA (ocekivano %s)" % L.fmt_int(exp)))
    # unutarnja konzistentnost
    cons = [("zbroj razreda = bilo koji dobitak", sum(cls.values()) == st["any"]),
            ("5+1 ili bolje = 5+1 + 6", st["p51"] == cls["5+1"] + cls["6"]),
            ("6 = 39 ishoda", st["p6"] == L.NBON and cls["6"] == L.NBON),
            ("raspodjela pogodaka zbraja se na 8.145.060", sum(st["H"]) == L.NDRAWS)]
    for name, good in cons:
        ok &= good
        lines.append("  %-44s %s" % (name, "OK" if good else "NE"))
    # cinjenica 1: sve kombinacije imaju iste brojeve
    f1 = L.eval_sets(binary, [[L.to_mask(c)] for c in FACT1_COMBOS])
    same = all(tuple(r[k] for k in KEYS) + tuple(r["H"]) == tuple(st[k] for k in KEYS) + tuple(st["H"]) for r in f1)
    ok &= same
    lines.append("  cinjenica 1: %d razlicitih kombinacija (npr. 1-6, 40-45) imaju identicne brojeve: %s"
                 % (len(FACT1_COMBOS), "OK" if same else "NE"))
    return ok, lines, st, cls


# ----------------------------------------------------------------------------- Faza 3
def optimize(binary, sbin, n, played, nosusj, maxc, label, candidates=()):
    """>= 20 pokretanja SA (l6eval) sa seedovima iz secrets, uz to skupovi iz kandidati.txt koji zadovoljavaju
    pravila, pa dorada svih (sustav.c refine: kaljenje s tocnim brojacima, do L.REFINE_MAX_N). Tocna
    evaluacija i leksikografski izbor su u evaluate_and_select."""
    t0 = time.time()
    valid, attempts, failed = [], 0, 0
    batches = [min(4, L.SA_RUNS), L.SA_RUNS - min(4, L.SA_RUNS)]
    for bi, b in enumerate(batches):
        if b <= 0:
            continue
        out = L.run_sa(binary, n, played, nosusj, maxc, [L.new_seed() for _ in range(b)])
        attempts += b
        for info, s in out:
            if info["fail"]:
                failed += 1
            else:
                valid.append((info, s))
        if bi == 0 and not valid:
            return {"ok": False, "why": "nijedno od prvih %d pokretanja nije naslo skup koji zadovoljava pravila "
                                        "(ostalo krsenja: %s)" % (b, ", ".join(str(i["viol"]) for i, _ in out)),
                    "attempts": attempts, "failed": failed, "secs": time.time() - t0}
    for _ in range(2):
        need = L.SA_RUNS - len(valid)
        if need <= 0:
            break
        out = L.run_sa(binary, n, played, nosusj, maxc, [L.new_seed() for _ in range(need)])
        attempts += need
        for info, s in out:
            if info["fail"]:
                failed += 1
            else:
                valid.append((info, s))
    if len(valid) < L.SA_RUNS:
        return {"ok": False, "why": "samo %d od %d pokretanja zadovoljava pravila (potrebno %d)"
                                    % (len(valid), attempts, L.SA_RUNS),
                "attempts": attempts, "failed": failed, "secs": time.time() - t0}
    bad = [i for i, (info, _) in enumerate(valid) if info["check"] != 1]
    if bad:
        raise Stop(5, "%s: samoprovjera inkrementalnih brojaca nije prosla u pokretanjima %s" % (label, bad))
    for i, (info, _) in enumerate(valid):
        info["src"] = "pokretanje SA %d" % (i + 1)
    n_sa, skipped = len(valid), []
    for k, s in enumerate(candidates, 1):
        v = L.rule_violations(s, played, nosusj, maxc)
        if v:
            skipped.append((k, v[0]))
        else:
            valid.append(({"check": 1, "src": "skup %d iz %s" % (k, L.CANDIDATES_FILE)}, list(s)))
    refine_secs = None
    if n <= L.REFINE_MAX_N:
        t1 = time.time()
        res = L.run_refine(sbin, [s for _, s in valid], played, nosusj, maxc, [L.new_seed() for _ in valid])
        for (info, _), r in zip(valid, res):
            if not r["ok"]:
                raise Stop(5, "%s: dorada (sustav.c refine) nije prosla samoprovjeru (%s)" % (label, info["src"]))
            info["refine"] = {k: r[k] for k in ("V", "V3_0", "moves", "polish", "secs")}
        valid = [(info, r["set"]) for (info, _), r in zip(valid, res)]
        refine_secs = time.time() - t1
    for info, s in valid:
        v = L.rule_violations(s, played, nosusj, maxc)
        if v:
            raise Stop(5, "%s: C pretraga vratila skup koji krsi pravila: %s" % (label, v[:3]))
    return {"ok": True, "valid": valid, "attempts": attempts, "failed": failed, "secs": time.time() - t0,
            "n_sa": n_sa, "n_cand": len(valid) - n_sa, "skipped": skipped, "refine_secs": refine_secs}


def evaluate_and_select(binary, opt, played, amounts, stake_c, prag_c, full=True):
    """Tocna evaluacija svih valjanih pokretanja i leksikografski izbor po portfelju
    (nove + uplacene; bez played.txt to je sam novi skup). Za izabrani skup (full) jos i
    tocna evaluacija samog novog skupa s iznosima i raspodjelom pogodaka."""
    sets = [s for _, s in opt["valid"]]
    ustats = L.eval_sets(binary, [played + s for s in sets], detail=False)
    cands = [(u, s, info) for u, (info, s) in zip(ustats, opt["valid"])]
    (u, s, info), ties = L.lexi_select(cands)
    st = L.eval_sets(binary, [s], amounts, stake_c, prag_c)[0] if full else None
    opt.update({"ties": ties})
    return u, st, s, info


# ----------------------------------------------------------------------------- Faza 4: backtest
def backtest(draws, combos, amounts):
    any_w = p4 = p5 = 0
    total = 0
    for d, b in draws:
        cl = [L.classify(t, d, b) for t in combos]
        ks = [L.popcount(t & d) for t in combos]
        any_w += any(c is not None for c in cl)
        p4 += max(ks) >= 4
        p5 += max(ks) >= 5
        if amounts:
            total += sum(amounts[c] for c in cl if c is not None)
    return {"any": any_w, "p4": p4, "p5": p5, "total": total}


# ----------------------------------------------------------------------------- izvjestaj
def plural(n, one, few, many):
    if n % 10 == 1 and n % 100 != 11:
        return one
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


def plural_komb(n):
    if n % 10 == 1 and n % 100 != 11:
        return "kombinacija"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "kombinacije"
    return "kombinacija"


def _best_sa_note(ctx):
    """Kad su u izboru i kandidati: najbolje pokretanje SA nakon dorade, za usporedbu (glavna izvlacenja)."""
    b = ctx.get("best_V")
    if not b or "kand" not in b or ctx.get("played"):
        return ""
    return " (najbolje pokretanje SA nakon dorade: P(bilo koji) %s)" % L.fmt_pct(Fraction(b["sa"][2], L.NDRAWS))


def build_report(ctx):
    cfg, n = ctx["cfg"], ctx["N"]
    combos = ctx["combos"]
    out = ["# Loto 6 – %d %s za izvlačenje %s" % (n, plural_komb(n), L.DRAW_LABEL.replace("nedjelja", "u nedjelju")),
           ""]
    out.append("Generirano %s · ulog %s = %d × %s (cijena iz config.py, provjerite je na uplatnom mjestu) · "
               "budžet %s · BEZ_SUSJEDNIH = %s · MAX_ZAJEDNICKIH = %d · već uplaćeno (played.txt): %d"
               % (ctx["when"], L.fmt_eur(ctx["stake"]), n, L.fmt_eur(cfg["CIJENA"]), L.fmt_eur(cfg["BUDZET_EUR"]),
                  cfg["BEZ_SUSJEDNIH"], cfg["MAX_ZAJEDNICKIH"], len(ctx["played"])))
    out.append("")
    if n <= LIST_MAX:
        cols = 1 if n <= 15 else 2 if n <= 40 else 3 if n <= 90 else 4 if n <= 160 else 5
        out.append("```text")
        cells = ["%3d) %s" % (i + 1, L.fmt_combo(m)) for i, m in enumerate(combos)]
        for r in range(0, len(cells), cols):
            out.append("  ".join(cells[r:r + cols]))
        out.append("```")
    else:
        out.append("Svih %d kombinacija je u `kombinacije.xlsx` (list „kombinacije”); izvještaj ih ne ponavlja da "
                   "ostane na jednoj stranici." % n)
    out.append("")
    ch, rnd, bnd, cost = ctx["chosen_stats"], ctx["rand_avg"], ctx["bounds"], ctx["costs"]
    out.append("| Kriterij | Skup | Prosjek 20 slučajnih | Gornja granica | Trošak BEZ_SUSJEDNIH | Trošak MAX_ZAJEDNICKIH |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for key, name in CRIT:
        if key == "p6":
            row = [name, L.fmt_odds(ch[key]), L.fmt_odds(rnd[key]), L.fmt_odds(bnd[key]), "–", "–"]
        else:
            row = [name, L.fmt_pct(Fraction(ch[key], L.NOUT)), L.fmt_pct(rnd[key] / L.NOUT),
                   L.fmt_pct(Fraction(bnd[key], L.NOUT))]
            for rule in ("BEZ_SUSJEDNIH", "MAX_ZAJEDNICKIH"):
                c = cost[rule]
                row.append(c if isinstance(c, str) else (L.fmt_pp(c[key]) if key in c else "–"))
        out.append("| " + " | ".join(row) + " |")
    if ctx["amounts"]:
        out.append("| P(povrat: ukupni dobitak ≥ ulog) | %s | %s | – | – | – |"
                   % (L.fmt_pct(Fraction(ch["ge_stake"], L.NOUT)), L.fmt_pct(rnd["ge_stake"] / L.NOUT)))
        out.append("| P(ukupni dobitak ≥ %s) | %s | %s | – | – | – |"
                   % (L.fmt_eur(cfg["PRAG_VELIKI"]), L.fmt_pct(Fraction(ch["ge_prag"], L.NOUT)),
                      L.fmt_pct(rnd["ge_prag"] / L.NOUT)))
    else:
        out.append("| P(povrat), P(≥ PRAG_VELIKI) | nije izračunato: prizes.csv nema iznose | – | – | – | – |")
    out.append("")
    pf = ctx.get("portfolio")
    if pf:
        m_pl = pf["M"]
        out.append("Portfelj = uplaćene (played.txt: %d) + nove (%d) = %d kombinacija:" % (m_pl, n, m_pl + n))
        out.append("")
        out.append("| Kriterij | Samo uplaćene (%d) | Uplaćene + nove (%d) | Uplaćene + %d slučajnih (prosjek 20) | "
                   "Gornja granica (%d) |" % (m_pl, m_pl + n, n, m_pl + n))
        out.append("|---|---:|---:|---:|---:|")
        for key, name in CRIT:
            if key == "p6":
                vals = [L.fmt_odds(pf["played"][key]), L.fmt_odds(pf["chosen"][key]), L.fmt_odds(pf["rand"][key]),
                        L.fmt_odds(pf["bounds"][key])]
            else:
                vals = [L.fmt_pct(Fraction(pf["played"][key], L.NOUT)), L.fmt_pct(Fraction(pf["chosen"][key], L.NOUT)),
                        L.fmt_pct(pf["rand"][key] / L.NOUT), L.fmt_pct(Fraction(pf["bounds"][key], L.NOUT))]
            out.append("| " + " | ".join([name] + vals) + " |")
        out.append("")
    if ctx["amounts"]:
        er = ctx["exp_return"]
        out.append("Ulog **%s** · očekivani povrat **%s** · očekivani gubitak **%s** (povrat po euru %s; jednako "
                   "za svaki izbor %d različitih kombinacija)." % (
                       L.fmt_eur(ctx["stake"]), L.fmt_eur(er), L.fmt_eur(ctx["stake"] - er),
                       L._fmt_dec(er / ctx["stake"], 4), n))
    else:
        out.append("Ulog **%s** · očekivani povrat i gubitak: nije izračunato (prizes.csv nema iznose)."
                   % L.fmt_eur(ctx["stake"]))
    out.append("")
    out.append("Napomene:")
    if ctx["amounts"]:
        out.append("- P(povrat) i P(≥ PRAG_VELIKI) su procjene: iznosi su parimutuelni (ovise o broju dobitnika), "
                   "a ovdje su prosjeci iz prizes.csv (za razred 6 trenutni jackpot).")
    if ctx["amounts"] and ch["ge_stake"] < rnd["ge_stake"]:
        out.append("- P(povrat) je niži od prosjeka slučajnih skupova: manje preklapanja znači češće barem neki "
                   "dobitak, ali rjeđe više dobitaka u istom izvlačenju; očekivani povrat je isti.")
    out.append("- Sve kombinacije jednako su vjerojatne; P(6) = N/8.145.060 i očekivani povrat po euru ne ovise o "
               "metodi (provjereno točnim prebrojavanjem).")
    if max(L.max_common(combos, ctx["played"]) + [0]) <= 3 and (not pf or pf["played_maxc"] <= 3):
        why = ("to slijedi iz pravila MAX_ZAJEDNICKIH ≤ 3, nije rezultat optimizacije" if cfg["MAX_ZAJEDNICKIH"] <= 3
               else "bez pravila MAX_ZAJEDNICKIH to je postigla optimizacija (prvi kriterij)")
        out.append("- P(5+) i P(5+1 ili bolje) su na gornjoj granici jer nijedan par%s ne dijeli više od 3 broja "
                   "(činjenica 4); %s, a više ne može ni jedna metoda." % (" (ni u portfelju)" if pf else "", why))
    if max(L.max_common(combos, ctx["played"]) + [0]) <= 1 and (not pf or pf["played_maxc"] <= 1):
        out.append("- P(4+) je na gornjoj granici jer nijedan par%s ne dijeli više od 1 broja (dvije kombinacije "
                   "mogu obje imati 4+ samo uz 2 zajednička broja); ostaje P(bilo koji)." % (" (ni u portfelju)"
                                                                                       if pf else ""))
    n_cand = ctx.get("n_cand", 0)
    out.append("- Optimizirano leksikografski: P(5+), zatim P(4+), zatim P(bilo koji); %d pokretanja SA%s%s; među "
               "jednako dobrima (razlika < 0,0001 pp) bira secrets%s. Sve brojke su točne (svih %s ishoda)."
               % (ctx["runs"], " i %d %s iz %s" % (n_cand, plural(n_cand, "skup", "skupa", "skupova"),
                                                   L.CANDIDATES_FILE) if n_cand else "",
                  ", svaki dorađen kaljenjem s točnim brojačima svih 8.145.060 izvlačenja (P(5+) i P(4+) se pri "
                  "tome ne smiju smanjiti)" if ctx.get("refined") else "",
                  "; izabran je %s%s" % (ctx["source"], _best_sa_note(ctx)) if ctx.get("source") else "",
                  L.fmt_int(L.NOUT)))
    if ctx.get("relabeled"):
        out.append("- BEZ_SUSJEDNIH bez troška: najbolji skup traži se bez tog pravila, a zatim se brojevi preimenuju "
                   "(permutacija 1–45, secrets) tako da nijedna kombinacija nema dva uzastopna broja. Izvlačenje je "
                   "simetrično na preimenovanje brojeva, pa su sve vjerojatnosti iste (provjereno točnim "
                   "prebrojavanjem).")
    if any(isinstance(c, dict) for c in cost.values()):
        out.append("- Trošak pravila = P(isti postupak bez pravila) − P(s pravilom)%s; vrijednosti oko 0 su unutar "
                   "šuma pretrage." % (", na portfelju (nove + uplaćene)" if ctx["union"] else ""))
    if ctx["union"]:
        out.append("- Uplaćene kombinacije (played.txt: %d) ulaze u pretragu kao fiksne, pa se optimizira portfelj; "
                   "prva tablica prikazuje samo nove, druga cijeli portfelj." % len(ctx["played"]))
    if ctx["backtest"]:
        bt = ctx["backtest"]
        out.append("- Backtest (history.csv, izvlačenja: %d; samo informativno): %s bi imao dobitak u %d, 4+ u %d, "
                   "5+ u %d izvlačenja; prosjek 20 slučajnih: %s / %s / %s.%s Prošla izvlačenja ne predviđaju "
                   "buduća i nisu utjecala na izbor." % (
                       bt["draws"], "novi skup" if "portfolio" in bt else "skup", bt["set"]["any"], bt["set"]["p4"],
                       bt["set"]["p5"], L._fmt_dec(bt["rand"]["any"], 1), L._fmt_dec(bt["rand"]["p4"], 1),
                       L._fmt_dec(bt["rand"]["p5"], 1),
                       (" Portfelj: %d / %d / %d (samo uplaćene: %d / %d / %d; uplaćene + slučajni: %s / %s / %s)." % (
                           bt["portfolio"]["any"], bt["portfolio"]["p4"], bt["portfolio"]["p5"],
                           bt["played"]["any"], bt["played"]["p4"], bt["played"]["p5"],
                           L._fmt_dec(bt["rand_portfolio"]["any"], 1), L._fmt_dec(bt["rand_portfolio"]["p4"], 1),
                           L._fmt_dec(bt["rand_portfolio"]["p5"], 1))) if "portfolio" in bt else ""))
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- glavni tok
def run(d):
    t_start = time.time()
    cfg_path = d / "config.py"
    try:
        cfg, missing = L.load_config(cfg_path)
    except L.InputError as e:
        raise Stop(2, "NIJE POKRENUTO: greska u config.py: %s. Nista nije generirano." % e)
    if missing:
        created = []
        if cfg is None:
            cfg_path.write_text(L.CONFIG_TEMPLATE, encoding="utf-8")
            created.append("config.py")
        for name, tpl in (("prizes.csv", L.PRIZES_TEMPLATE), ("played.txt", L.PLAYED_TEMPLATE)):
            if not (d / name).exists():
                (d / name).write_text(tpl, encoding="utf-8")
                created.append(name)
        msg = ["NIJE POKRENUTO: u config.py nisu upisani %s. Nista nije generirano ni optimizirano." % ", ".join(missing)]
        if created:
            msg.append("Napravljeni predlosci: %s (u %s)." % (", ".join(created), d))
        msg.append("Upisite u config.py:")
        if "N" in missing:
            msg.append("  N = ...            broj novih kombinacija (cijeli broj >= 1)")
        if "CIJENA" in missing:
            msg.append("  CIJENA = ...       cijena jedne kombinacije u EUR (provjerite na uplatnom mjestu)")
        if "BUDZET_EUR" in missing:
            msg.append("  BUDZET_EUR = ...   najvise EUR za nove kombinacije; mora vrijediti N * CIJENA <= BUDZET_EUR")
        msg.append("Zadano (moze se promijeniti): PRAG_VELIKI = 10000, BEZ_SUSJEDNIH = True, MAX_ZAJEDNICKIH = 3.")
        msg.append("Neobavezno: prizes.csv (prosjek stvarnih isplata zadnjih 10 izvlacenja po razredu, za razred 6 "
                   "trenutni jackpot), played.txt (vec uplacene kombinacije), history.csv (prosla izvlacenja: "
                   "datum,b1..b6,dopunski; samo informativni backtest).")
        msg.append("Zatim ponovno pokrenite: python3 l6.py")
        raise Stop(2, "\n".join(msg))

    n = cfg["N"]
    stake = Decimal(n) * cfg["CIJENA"]
    # ---------------- provjera budzeta: prije svega ostalog
    if stake > cfg["BUDZET_EUR"]:
        raise Stop(3, "NIJE POKRENUTO: budzet premasen: N * CIJENA = %d * %s = %s > BUDZET_EUR = %s. "
                      "Nista nije generirano. Uskladite N i BUDZET_EUR u config.py."
                   % (n, L.fmt_eur(cfg["CIJENA"]), L.fmt_eur(stake), L.fmt_eur(cfg["BUDZET_EUR"])))
    say("Loto 6, izvlacenje %s: N = %d, ulog %d * %s = %s <= budzet %s." % (
        L.DRAW_LABEL, n, n, L.fmt_eur(cfg["CIJENA"]), L.fmt_eur(stake), L.fmt_eur(cfg["BUDZET_EUR"])))
    if cfg["defaults_used"]:
        say("  (zadane vrijednosti za: %s)" % ", ".join(cfg["defaults_used"]))
    nosusj, maxc = cfg["BEZ_SUSJEDNIH"], cfg["MAX_ZAJEDNICKIH"]
    stake_c = L.euro_cents(stake)
    prag_c = L.euro_cents(cfg["PRAG_VELIKI"])

    # ---------------- ostali ulazi
    pz = d / "prizes.csv"
    amounts = None
    try:
        if not pz.exists():
            pz.write_text(L.PRIZES_TEMPLATE, encoding="utf-8")
            say("prizes.csv ne postoji: napravljen predlozak s praznim iznosima; preskacem sve sto ovisi o iznosima.")
        else:
            amounts, msgs = L.load_prizes(pz)
            for m in msgs:
                say(m + "; preskacem sve sto ovisi o iznosima.")
            if amounts:
                say("Iznosi (EUR): " + ", ".join("%s = %s" % (c, L._fmt_dec(Decimal(amounts[c]) / 100, 2))
                                                 for c in L.CLASSES))
        pl = d / "played.txt"
        if not pl.exists():
            pl.write_text(L.PLAYED_TEMPLATE, encoding="utf-8")
            played = []
        else:
            played = L.load_played(pl)
    except L.InputError as e:
        raise Stop(2, "NIJE POKRENUTO: %s. Nista nije generirano." % e)
    uniq_played = list(dict.fromkeys(played))
    if len(uniq_played) != len(played):
        say("Upozorenje: played.txt sadrzi istu kombinaciju vise puta (%d redaka, %d razlicitih)."
            % (len(played), len(uniq_played)))
    for i, p in enumerate(uniq_played):
        if nosusj and L.has_consecutive(p):
            say("Upozorenje: uplacena kombinacija %s ima susjedne brojeve (vec je uplacena, ne mijenja se)."
                % L.fmt_combo(p))
        for q in uniq_played[i + 1:]:
            if L.popcount(p & q) > maxc:
                say("Upozorenje: uplacene %s i %s dijele %d brojeva (vec su uplacene)."
                    % (L.fmt_combo(p), L.fmt_combo(q), L.popcount(p & q)))
    say("Uplacene kombinacije (played.txt): %d." % len(uniq_played))
    cands = []
    cp = d / L.CANDIDATES_FILE
    if cp.exists():
        try:
            cands = L.load_candidates(cp, n)
        except L.InputError as e:
            raise Stop(2, "NIJE POKRENUTO: %s. Nista nije generirano." % e)
        say("%s: %d %s (natjecu se ravnopravno s pokretanjima SA)." % (
            L.CANDIDATES_FILE, len(cands), plural(len(cands), "dodatni pocetni skup", "dodatna pocetna skupa",
                                                  "dodatnih pocetnih skupova")))
    history = None
    hp = d / "history.csv"
    if hp.exists():
        draws, skipped = L.load_history(hp)
        history = draws
        say("history.csv: %d izvlacenja%s (samo informativni backtest)."
            % (len(draws), ", preskoceno %d redaka" % skipped if skipped else ""))

    # ---------------- Faza 1: C evaluator i testovi jedne kombinacije
    try:
        binary = L.ensure_binary()
    except L.EvalError as e:
        raise Stop(4, "NIJE POKRENUTO: C evaluator se ne moze prevesti ili pokrenuti (%s). "
                      "Nijedan skup nije prikazan kao optimiziran." % e)
    sbin = None
    if n <= L.REFINE_MAX_N:
        try:
            sbin = L.ensure_binary(name="sustav")
        except L.EvalError as e:
            raise Stop(4, "NIJE POKRENUTO: sustav.c (dorada s tocnim brojacima) se ne moze prevesti (%s). "
                          "Nijedan skup nije prikazan kao optimiziran." % e)
    say("Faza 1: testovi jedne kombinacije %s:" % " ".join(map(str, TEST_COMBO)))
    ok, lines, single, single_cls = phase1(binary)
    for ln in lines:
        say(ln)
    if not ok:
        raise Stop(5, "GRESKA: evaluator ne reproducira ocekivane brojeve. Zaustavljeno; nista nije generirano.")
    pairs = L.pairs_table(binary)
    # oba >= 4 tek uz >= 2 zajednicka broja, oba >= 5 tek uz >= 4 zajednicka
    f4 = all(pairs[m][1] == 0 for m in range(2)) and all(pairs[m][2] == 0 for m in range(4)) and pairs[2][1] > 0 \
        and pairs[4][2] > 0
    say("  cinjenica 4 (par s m zajednickih; izvlacenja s oba >= 4 / oba >= 5): "
        + ", ".join("m=%d: %s/%s" % (m, L.fmt_int(pairs[m][1]), L.fmt_int(pairs[m][2])) for m in range(L.KK))
        + ("  OK" if f4 else "  NE"))
    if not f4:
        raise Stop(5, "GRESKA: cinjenica 4 nije potvrdena.")

    # ---------------- Faza 3: optimizacija (glavna pravila)
    # BEZ_SUSJEDNIH bez uplacenih: trazi se bez pravila, pa se brojevi preimenuju (vjerojatnosti su iste)
    relabel_try = nosusj and not uniq_played
    s_nosusj = False if relabel_try else nosusj
    say("Faza 3: %d pokretanja SA (N = %d, BEZ_SUSJEDNIH = %s%s, MAX_ZAJEDNICKIH = %d, uzorak %s izvlacenja, "
        "%d koraka)%s; %s..." % (
            L.SA_RUNS, n, nosusj, " - u pretrazi iskljuceno, postize se preimenovanjem brojeva" if relabel_try else "",
            maxc, L.fmt_int(L.SA_SAMPLE), L.sa_steps(n),
            " + %d %s iz %s" % (len(cands), plural(len(cands), "skup", "skupa", "skupova"), L.CANDIDATES_FILE)
            if cands else "",
            "dorada svakog: %d koraka kaljenja s tocnim brojacima + poliranje" % (L.REFINE_STEPS_PER_COMBO * n)
            if sbin else "bez dorade (N > %d)" % L.REFINE_MAX_N))

    def search(ns, label):
        res = optimize(binary, sbin, n, uniq_played, ns, maxc, label, cands)
        if not res["ok"]:
            raise Stop(5, "NIJE POKRENUTO DO KRAJA: %s (N = %d, BEZ_SUSJEDNIH = %s, MAX_ZAJEDNICKIH = %d). "
                          "Nista nije generirano ni prikazano kao optimizirano." % (res["why"], n, ns, maxc))
        for k, why in res["skipped"]:
            say("  %s: skup %d preskocen (%s)" % (L.CANDIDATES_FILE, k, why))
        sel = evaluate_and_select(binary, res, uniq_played, amounts, stake_c, prag_c)
        say("  %d pokretanja SA (%d pokusaja)%s, %.1f s; izabrano medu %d jednako dobrih (secrets): %s."
            % (res["n_sa"], res["attempts"], " + %d iz %s" % (res["n_cand"], L.CANDIDATES_FILE) if res["n_cand"]
               else "", res["secs"], res["ties"], sel[3]["src"]))
        if res["refine_secs"] is not None:
            gains = [info["refine"]["V"][2] - info["refine"]["V3_0"] for info, _ in res["valid"]]
            best = {}
            for i, (info, _) in enumerate(res["valid"]):
                grp = "sa" if i < res["n_sa"] else "kand"
                best[grp] = max(best.get(grp, info["refine"]["V"]), info["refine"]["V"])
            res["best_V"] = best
            say("  dorada (%.1f s): bilo koji dobitak +%s glavnih izvlacenja u prosjeku (najvise +%s); najbolje "
                "(5+, 4+, bilo koji; glavna izvlacenja): pokretanja SA %s%s"
                % (res["refine_secs"], L._fmt_dec(Fraction(sum(gains), len(gains)), 1), L.fmt_int(max(gains)),
                   "/".join(L.fmt_int(v) for v in best["sa"]),
                   ", %s %s" % (L.CANDIDATES_FILE, "/".join(L.fmt_int(v) for v in best["kand"])) if "kand" in best
                   else ""))
        return res, sel

    main, (chosen_u, chosen_st, chosen_set, chosen_info) = search(s_nosusj, "glavna pravila")
    costs, relabeled = {}, False
    if relabel_try:
        r = L.relabel_no_consecutive(chosen_set)
        if r is not None:
            new_set = r[0]
            new_st = L.eval_sets(binary, [new_set], amounts, stake_c, prag_c)[0]
            same = all(new_st[k] == chosen_st[k] for k in KEYS + ("ge_stake", "ge_prag", "sum")) \
                and new_st["H"] == chosen_st["H"] \
                and sorted(L.max_common(new_set, [])) == sorted(L.max_common(chosen_set, []))
            if not same:
                raise Stop(5, "GRESKA: preimenovanje brojeva promijenilo je vjerojatnosti. Nista nije generirano.")
            chosen_set, chosen_st = new_set, new_st
            chosen_u = L.eval_sets(binary, [new_set], detail=False)[0]
            costs["BEZ_SUSJEDNIH"] = "0 (preimenovanje)"
            relabeled = True
            say("  BEZ_SUSJEDNIH: brojevi izabranog skupa preimenovani (permutacija 1-45, secrets): nijedna kombinacija "
                "nema susjedne brojeve, sve vjerojatnosti iste (provjereno) => trosak 0.")
        else:
            say("  BEZ_SUSJEDNIH: preimenovanje bez susjednih brojeva nije pronadeno; pretraga s pravilom...")
            free_u, s_nosusj = chosen_u, True
            main, (chosen_u, chosen_st, chosen_set, chosen_info) = search(True, "glavna pravila")
            costs["BEZ_SUSJEDNIH"] = {k: Fraction(free_u[k] - chosen_u[k], L.NOUT) for k in ("any", "p4", "p5")}

    # ---------------- Faza 2: zastite i trosak pravila
    viol = L.rule_violations(chosen_set, uniq_played, nosusj, maxc)
    if viol:
        raise Stop(5, "GRESKA: izabrani skup krsi pravila: %s" % viol[:5])
    say("Faza 2: izabrani skup: 6 razlicitih brojeva 1-45 u svakoj kombinaciji, bez duplikata (i s played.txt)%s%s."
        % (", bez susjednih brojeva" if nosusj else "",
           ", MAX_ZAJEDNICKIH = %d i prema played.txt" % maxc if maxc < MAXC_FREE else ""))
    variants = [("BEZ_SUSJEDNIH", nosusj, (False, maxc)), ("MAX_ZAJEDNICKIH", maxc < MAXC_FREE, (s_nosusj, MAXC_FREE))]
    for rule, active, (ns, mc) in variants:
        if rule in costs:
            if isinstance(costs[rule], dict):
                say("  trosak %s: bilo koji %s, 4+ %s, 5+ %s" % (rule, L.fmt_pp(costs[rule]["any"]),
                                                               L.fmt_pp(costs[rule]["p4"]), L.fmt_pp(costs[rule]["p5"])))
            continue
        if not active:
            costs[rule] = "isključeno" if rule == "BEZ_SUSJEDNIH" else "ne ograničava (%d)" % MAXC_FREE
            continue
        say("  trosak %s: %d pokretanja bez tog pravila..." % (rule, L.SA_RUNS))
        alt = optimize(binary, sbin, n, uniq_played, ns, mc, "bez " + rule, cands)
        if not alt["ok"]:
            costs[rule] = "nije izračunato"
            say("  bez %s: %s" % (rule, alt["why"]))
            continue
        alt_u, _, _, _ = evaluate_and_select(binary, alt, uniq_played, None, 0, 0, full=False)
        costs[rule] = {k: Fraction(alt_u[k] - chosen_u[k], L.NOUT) for k in ("any", "p4", "p5")}
        say("  trosak %s: bilo koji %s, 4+ %s, 5+ %s" % (rule, L.fmt_pp(costs[rule]["any"]),
                                                       L.fmt_pp(costs[rule]["p4"]), L.fmt_pp(costs[rule]["p5"])))

    # ---------------- Faza 4: usporedbe
    say("Faza 4: 20 slucajnih skupova (N = %d, secrets), isti evaluator..." % n)
    rsets = [L.random_set(n, uniq_played) for _ in range(20)]
    rstats = L.eval_sets(binary, rsets, amounts, stake_c, prag_c)
    rand_avg = {k: Fraction(sum(r[k] for r in rstats), 20) for k in KEYS + ("ge_stake", "ge_prag")}
    single_cnt = {k: single[k] for k in KEYS}
    bounds = {k: min(L.NOUT, n * v) for k, v in single_cnt.items()}
    errors = []
    for k, name in CRIT:
        if chosen_st[k] > bounds[k]:
            errors.append("%s iznad gornje granice" % name)
        if chosen_st[k] * 20 < sum(r[k] for r in rstats):
            errors.append("%s ispod prosjeka slucajnih" % name)
    # cinjenice 2 i 3 na izabranom i slucajnim skupovima
    for st in [chosen_st] + rstats:
        if st["p6"] != L.NBON * st["n"]:
            errors.append("cinjenica 2: P(6) != N/8.145.060")
        if st["H"] != [st["n"] * h for h in single["H"]]:
            errors.append("cinjenica 3: raspodjela pogodaka nije N puta raspodjela jedne kombinacije")
        if amounts:
            one = sum(single_cls[c] * amounts[c] for c in L.CLASSES)
            if st["sum"] != st["n"] * one:
                errors.append("cinjenica 3: ocekivani povrat ovisi o izboru")
    portfolio = None
    mc_list = L.max_common(chosen_set, uniq_played)
    if uniq_played:
        # portfelj (nove + uplacene) prema granici (N+M)*p i prema uplacenima + slucajnim novima
        m_all = n + len(uniq_played)
        rust = L.eval_sets(binary, [uniq_played + s for s in rsets], detail=False)
        played_only = L.eval_sets(binary, [uniq_played], detail=False)[0]
        bounds_u = {k: min(L.NOUT, m_all * single_cnt[k]) for k in KEYS}
        for k, name in CRIT:
            if chosen_u[k] > bounds_u[k]:
                errors.append("portfelj: %s iznad gornje granice" % name)
            if chosen_u[k] * 20 < sum(r[k] for r in rust):
                errors.append("portfelj: %s ispod prosjeka slucajnih" % name)
            if chosen_u[k] < played_only[k]:
                errors.append("portfelj: %s manji od samih uplacenih" % name)
        played_maxc = max(L.max_common(uniq_played, []) + [0])
        if max(mc_list + [played_maxc]) <= 3 and (chosen_u["p5"] != bounds_u["p5"] or chosen_u["p51"] != bounds_u["p51"]):
            errors.append("cinjenica 4: portfelj nije na gornjoj granici za 5+ / 5+1 ili bolje")
        if chosen_u["p6"] != L.NBON * m_all:
            errors.append("cinjenica 2: portfelj P(6) != (N+M)/8.145.060")
        portfolio = {"M": len(uniq_played), "played": played_only, "chosen": chosen_u, "bounds": bounds_u,
                     "rand": {k: Fraction(sum(r[k] for r in rust), 20) for k in KEYS}, "played_maxc": played_maxc}
    if max(mc_list + [0]) <= 3 and chosen_st["p51"] != n * single["p51"]:
        errors.append("cinjenica 4: P(5+1 ili bolje) nije na gornjoj granici")
    if max(mc_list + [0]) <= 3 and chosen_st["p5"] != n * single["p5"]:
        errors.append("cinjenica 4: P(5+) nije na gornjoj granici")
    if errors:
        raise Stop(5, "GRESKA u provjerama: %s. Nista nije generirano." % "; ".join(dict.fromkeys(errors)))
    say("  sve vrijednosti <= gornje granice i >= prosjeka slucajnih; cinjenice 2-4 potvrdene.")

    union = chosen_u if uniq_played else None
    bt = None
    if history:
        bt = {"draws": len(history), "set": backtest(history, chosen_set, amounts)}
        rb = [backtest(history, s, amounts) for s in rsets]
        bt["rand"] = {k: Fraction(sum(r[k] for r in rb), 20) for k in ("any", "p4", "p5", "total")}
        if uniq_played:
            bt["played"] = backtest(history, uniq_played, amounts)
            bt["portfolio"] = backtest(history, uniq_played + chosen_set, amounts)
            rbp = [backtest(history, uniq_played + s, amounts) for s in rsets]
            bt["rand_portfolio"] = {k: Fraction(sum(r[k] for r in rbp), 20) for k in ("any", "p4", "p5", "total")}

    # ---------------- Faza 5: izlaz
    order = sorted(range(n), key=lambda i: L.from_mask(chosen_set[i]))
    combos = [chosen_set[i] for i in order]
    mcs = [mc_list[i] for i in order]
    rows = [[i + 1] + L.from_mask(m) + [mcs[i], "DA" if L.has_consecutive(m) else "NE"] for i, m in enumerate(combos)]
    L.write_xlsx(d / "kombinacije.xlsx", "kombinacije", L.XLSX_HEADERS, rows)
    exp_return = None
    if amounts:
        exp_return = Decimal(chosen_st["sum"]) / Decimal(L.NOUT) / 100
    ctx = {"cfg": cfg, "N": n, "combos": combos, "stake": stake, "played": uniq_played,
           "when": datetime.now().strftime("%d.%m.%Y. %H:%M"), "chosen_stats": chosen_st, "rand_avg": rand_avg,
           "bounds": bounds, "costs": costs, "amounts": amounts, "exp_return": exp_return, "union": union,
           "backtest": bt, "runs": main["n_sa"], "portfolio": portfolio, "n_cand": main["n_cand"],
           "refined": main["refine_secs"] is not None, "relabeled": relabeled, "source": chosen_info["src"],
           "best_V": main.get("best_V")}
    (d / "report.md").write_text(build_report(ctx), encoding="utf-8")

    # ---------------- sazetak
    say("")
    say("SAZETAK (tocno, od %s ishoda = 8.145.060 glavnih izvlacenja x 39 dopunskih):" % L.fmt_int(L.NOUT))
    for k, name in CRIT:
        say("  %-22s skup %13s (%s)   slucajni prosjek %s   granica %s"
            % (name, L.fmt_int(chosen_st[k]), L.fmt_pct(Fraction(chosen_st[k], L.NOUT)),
               L.fmt_pct(rand_avg[k] / L.NOUT), L.fmt_pct(Fraction(bounds[k], L.NOUT))))
    say("  P(6) = %s" % L.fmt_odds(chosen_st["p6"]))
    if portfolio:
        say("  portfelj (uplacene %d + nove %d = %d):" % (portfolio["M"], n, portfolio["M"] + n))
        for k, name in CRIT:
            say("  %-22s portfelj %13s (%s)   samo uplacene %s   uplacene + slucajni %s   granica %s"
                % (name, L.fmt_int(chosen_u[k]), L.fmt_pct(Fraction(chosen_u[k], L.NOUT)),
                   L.fmt_pct(Fraction(portfolio["played"][k], L.NOUT)), L.fmt_pct(portfolio["rand"][k] / L.NOUT),
                   L.fmt_pct(Fraction(portfolio["bounds"][k], L.NOUT))))
        say("  portfelj P(6) = %s" % L.fmt_odds(chosen_u["p6"]))
    if amounts:
        say("  P(povrat >= ulog)       %s (%s)   P(>= %s) %s  [procjene, parimutuel]"
            % (L.fmt_int(chosen_st["ge_stake"]), L.fmt_pct(Fraction(chosen_st["ge_stake"], L.NOUT)),
               L.fmt_eur(cfg["PRAG_VELIKI"]), L.fmt_pct(Fraction(chosen_st["ge_prag"], L.NOUT))))
        say("  ulog %s, ocekivani povrat %s, ocekivani gubitak %s"
            % (L.fmt_eur(stake), L.fmt_eur(exp_return), L.fmt_eur(stake - exp_return)))
    say("  tocan prolaz za izabrani skup: %.3f s; ukupno %.1f s" % (chosen_st["secs"], time.time() - t_start))
    say("Zapisano: %s, %s" % (d / "kombinacije.xlsx", d / "report.md"))
    return 0


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description="Loto 6: N kombinacija za izvlacenje %s" % L.DRAW_LABEL)
    ap.add_argument("--dir", default=str(L.PROJECT_DIR), help="direktorij s ulazima i izlazima")
    args = ap.parse_args(argv)
    d = Path(args.dir).resolve()
    try:
        return run(d)
    except Stop as e:
        say(e.msg)
        stale = [x for x in ("kombinacije.xlsx", "report.md") if (d / x).exists()]
        if stale and e.code != 0:
            say("Napomena: postojeci %s potjecu iz ranijeg pokretanja i nisu azurirani." % ", ".join(stale))
        return e.code
    except L.EvalError as e:
        say("NIJE POKRENUTO DO KRAJA: %s. Nijedan skup nije prikazan kao optimiziran." % e)
        return 4


if __name__ == "__main__":
    sys.exit(main())
