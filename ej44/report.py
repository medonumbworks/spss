#!/usr/bin/env python3
"""FAZA 6: report.md i best_set.xlsx iz results/summary.json (sve brojke su egzaktne iz evaluator.c)."""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction

import ej44common as C

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "results", "summary.json"), encoding="utf-8"))
T = S["total_draws"]
N = S["config"]["N"]
ULOG = S["config"]["ulog"]
FIN = S["final"]
VAR = [v for v in ("A", "B", "C", "D") if v in FIN]
NAMES = {"A": "A – max P(bilo kakav dobitak)",
         "B": "B – max P(povrat ≥ 88 €) uz P(bilo kakav) ≥ 75 %",
         "C": "C – max P(I–VII) uz P(bilo kakav) ≥ 75 %",
         "D": "D – preporučeni kompromis 0,6·P_any + 0,3·P_ret + 0,1·P_I–VII (normirano)",
         "A_slobodno": "A bez ograde raspršenosti (usporedba)"}


def fr(x):
    if isinstance(x, dict):
        return Fraction(x["num"], x["den"])
    return Fraction(x)


def p(c, k):
    return Fraction(c[k], T)


def pc(x, d=4):
    return C.pct(x, d)


def pp(x, d=4):
    return C.hr_num(float(x) * 100, d) + " pp"


def rows_of(c):
    return [(tuple(m), tuple(e)) for m, e in c["rows"]]


def lines_block(c):
    out = []
    for i, r in enumerate(sorted(rows_of(c)), 1):
        out.append(f"{i:2d}. {C.format_row(r)}")
    return "\n".join(out)


def main():
    rnd = {k: fr(v) for k, v in S["random"]["avg"].items()}
    bnd = {k: fr(v) for k, v in S["bounds"].items()}
    costs = S["costs_pp"]
    checks = S["checks"]
    nbad = sum(1 for c in checks if not c["ok"])
    L = []
    L.append("# ej44 – 44 jednostavna retka Eurojackpota\n")
    if nbad == 0:
        L.append("Sve je izračunato i pokrenuto u kodu; svaka brojka u ovom izvještaju dolazi iz egzaktnog "
                 f"prebrojavanja svih {C.hr_num(T, 0)} mogućih izvlačenja (evaluator.c), "
                 f"a sve {len(checks)} automatskih provjera je prošlo.\n")
    else:
        L.append(f"**UPOZORENJE: {nbad} automatskih provjera NIJE prošlo – vidi odjeljak Provjere.**\n")
    L.append(f"Ulog: {N} redaka × {C.hr_num(S['config']['cijena_retka'])} € = **{C.hr_num(ULOG)} €**. "
             f"Pokretanja po varijanti: {S['runs_per_variant']} (sjemena i početni skupovi iz `secrets`). "
             f"Ukupno vrijeme izračuna: {C.hr_num(S['seconds'], 0)} s.\n")

    # (2) tablica
    L.append("## Usporedba varijanti (egzaktno)\n")
    hdr = "| mjera | " + " | ".join(VAR) + " | A bez ograde | prosjek 20 slučajnih | gornja granica |"
    L.append(hdr)
    L.append("|" + "---|" * (len(VAR) + 4))
    rows_def = [("P(bilo kakav dobitak)", "any", 4), (f"P(povrat ≥ {C.hr_num(ULOG, 0)} €)", "ret", 5),
                ("P(I–VII)", "hi", 5), ("P(IV ili bolje)", "iv", 6)]
    for lab, k, d in rows_def:
        cells = [pc(p(FIN[v], k), d) for v in VAR]
        af = pc(p(FIN["A_slobodno"], k), d) if "A_slobodno" in FIN else "–"
        bb = pc(bnd[k], d) + (" (Markov)" if k == "ret" else "")
        L.append(f"| {lab} | " + " | ".join(cells) + f" | {af} | {pc(rnd[k], d)} | {bb} |")
    L.append("| P(I) jackpot | " + " | ".join(C.one_in(p(FIN[v], "jackpot")) for v in VAR) +
             f" | {C.one_in(p(FIN['A_slobodno'], 'jackpot')) if 'A_slobodno' in FIN else '–'} | "
             f"{C.one_in(rnd['jackpot'])} | {C.one_in(bnd['jackpot'])} |")
    L.append("| D-ocjena (normirano) | " + " | ".join(C.hr_num(float(fr(FIN[v]["score"])), 5) for v in VAR) +
             f" | – | {C.hr_num(float(rnd['score']), 5)} | 1 |")
    L.append("")
    L.append("Normiranje D-ocjene najboljim vrijednostima varijanti: "
             f"P_any* = {pc(fr(S['norm']['any']))} (A), P_ret* = {pc(fr(S['norm']['ret']), 5)} (B), "
             f"P_I–VII* = {pc(fr(S['norm']['hi']), 5)} (C).\n")
    L.append("**Trošak ograda (u postotnim bodovima):**\n")
    if "A" in costs:
        ca = costs["A"]
        if ca > 0:
            L.append(f"- A: najbolji skup bez ograde raspršenosti ima P(bilo kakav) veći za **{C.hr_num(ca, 4)} pp** "
                     f"({pc(p(FIN['A_slobodno'], 'any'))} prema {pc(p(FIN['A'], 'any'))}); to je izračunati trošak ograde. "
                     "Ograda je ipak zadržana kao tvrda (prema zadatku), a slobodni skup je u sets/A_slobodno.txt.")
        else:
            L.append(f"- A: pretraga bez ograde ({S['runs_per_variant']} pokretanja) nije našla bolji skup "
                     f"(razlika {C.hr_num(ca, 4)} pp), dakle nije dokazano da ograda išta košta.")
    if "C" in costs:
        L.append(f"- C: {costs.get('C_note', '')} (trošak 0 pp, dokazano: nijedan skup ne može premašiti 44 × P po retku).")
    L.append("- B i D: trošak ograde bez ograničenja nije izračunat u zadanom roku (slobodna pretraga za povrat je spora); "
             "zato se za B i D ne tvrdi ništa o trošku ograde.")
    L.append(f"- Dodatna pravila oblika nisu uvedena; korisnik nije dodao nijedno izričito pravilo.\n")

    # (1) retci
    for v in VAR:
        c = FIN[v]
        L.append(f"## {NAMES[v]}\n")
        if v == "D" and c.get("source_variant", "D") != "D":
            L.append(f"Najbolji skup po D-ocjeni među svim egzaktno vrednovanim kandidatima (s ogradom i P(bilo kakav) ≥ 75 %) "
                     f"potječe iz pokretanja varijante {c['source_variant']}; najbolje samo D-pokretanje imalo je manju D-ocjenu.\n")
        L.append(f"P(bilo kakav) {pc(p(c, 'any'))} · P(povrat ≥ {C.hr_num(ULOG, 0)} €) {pc(p(c, 'ret'), 5)} · "
                 f"P(I–VII) {pc(p(c, 'hi'), 5)} · P(IV+) {pc(p(c, 'iv'), 6)} · P(I) {C.one_in(p(c, 'jackpot'))}\n")
        L.append("```")
        L.append(lines_block(c))
        L.append("```\n")
    if "A_slobodno" in FIN:
        c = FIN["A_slobodno"]
        L.append(f"## {NAMES['A_slobodno']}\n")
        d = c["dispersion"]
        L.append(f"P(bilo kakav) {pc(p(c, 'any'))}; raspon korištenja glavnih {d['main_usage_spread']}, Euro "
                 f"{d['euro_usage_spread']}, ponovljenih Euro parova {d['repeated_euro_pairs']}. "
                 "Nije preporuka (krši ogradu raspršenosti), služi samo za mjerenje troška ograde.\n")
        L.append("```")
        L.append(lines_block(c))
        L.append("```\n")

    # (3) raspršenost
    L.append("## Raspršenost\n")
    L.append("| mjera | " + " | ".join(VAR) + " |")
    L.append("|" + "---|" * (len(VAR) + 1))
    D = {v: FIN[v]["dispersion"] for v in VAR}
    for lab, f in [("korištenje glavnih (min–max)", lambda d: f"{min(d['main_usage'].values())}–{max(d['main_usage'].values())}"),
                   ("korištenje Euro (min–max)", lambda d: f"{min(d['euro_usage'].values())}–{max(d['euro_usage'].values())}"),
                   ("max preklapanje glavnih (2 retka)", lambda d: str(d["max_main_overlap"])),
                   ("prosječno preklapanje glavnih", lambda d: C.hr_num(d["mean_main_overlap"], 4)),
                   ("parovi redaka po preklapanju 0/1/2/3/4/5", lambda d: "/".join(str(d["main_overlap_hist"].get(str(k), d["main_overlap_hist"].get(k, 0))) for k in range(6))),
                   ("ponovljeni parovi glavnih brojeva", lambda d: str(d["repeated_main_pairs"])),
                   ("ponovljeni Euro parovi", lambda d: str(d["repeated_euro_pairs"])),
                   ("pakiranje (svaka 2 retka ≤ 1 zajednički)", lambda d: "da" if d["is_packing"] else "ne")]:
        L.append(f"| {lab} | " + " | ".join(f(D[v]) for v in VAR) + " |")
    L.append("")
    L.append("Udio brojeva 1–31 u glavnim brojevima i broj vidljivih uzoraka (uzastopni brojevi, aritmetički nizovi od 3, "
             "uzastopni Euro brojevi) prije → poslije tie-breaka preimenovanjem (vjerojatnosti egzaktno iste):\n")
    for v in VAR:
        c = FIN[v]
        L.append(f"- {v}: udio 1–31 {C.hr_num(100 * c['low_share_before'], 1)} % → {C.hr_num(100 * c['low_share_after'], 1)} %, "
                 f"uzorci {c['pattern_before']} → {c['pattern_after']}, iste vjerojatnosti: {'da' if c['relabel_identical'] else 'NE'}")
    L.append("")
    for v in VAR:
        d = D[v]
        um = {int(k): x for k, x in d["main_usage"].items()}
        ue = {int(k): x for k, x in d["euro_usage"].items()}
        L.append(f"**{v} – korištenje glavnih brojeva** (broj: puta): " +
                 ", ".join(f"{k}:{um[k]}" for k in range(1, 51)))
        L.append("")
        L.append(f"**{v} – korištenje Euro brojeva**: " + ", ".join(f"{k}:{ue[k]}" for k in range(1, 13)))
        L.append("")

    # (4) ulog i očekivanje
    ev = {v: Fraction(FIN[v]["prize_sum_cents"], 100 * T) for v in VAR}
    L.append("## Ulog i očekivani povrat\n")
    L.append(f"Ukupni ulog je {C.hr_num(ULOG)} €. Očekivani povrat je u svim varijantama isti "
             f"({'; '.join(f'{v}: {C.hr_num(float(ev[v]), 4)} €' for v in VAR)}, tj. "
             f"{C.hr_num(float(ev[VAR[0]]) / ULOG * 100, 2)} % uloga), jer svaki od 44 različita retka ima isto očekivanje; "
             "optimizacija mijenja samo raspodjelu ishoda, ne očekivanje.\n")
    L.append(f"**Napomena:** P(povrat ≥ {C.hr_num(ULOG, 0)} €) izračunata je prema iznosima iz prizes.csv "
             f"({', '.join(f'{k} {v} €' for k, v in S['prizes_eur'].items())}); razredi I–III računaju se kao siguran povrat. "
             "Stvarni iznosi su parimutuelni (ovise o uplati i broju dobitnika), pa je ta vjerojatnost procjena uz te iznose.\n")

    # (5) preporuka
    rec = "A"          # leksikografski cilj zadatka: tvrdo P(any) >= 75 %, zatim max P(any), zatim P(povrat), zatim P(I-VII)
    a, b = FIN["A"], FIN["B"]
    L.append("## Preporuka\n")
    L.append(f"Preporučujem **varijantu A**. Zadani leksikografski cilj je: tvrdo P(bilo kakav) ≥ 75 %, zatim najveći "
             f"P(bilo kakav), pa tek onda povrat i I–VII. A daje najveći P(bilo kakav) {pc(p(a, 'any'))} "
             f"(slučajni skup u prosjeku {pc(rnd['any'])}), a P(I–VII) {pc(p(a, 'hi'), 5)} je praktički na apsolutnoj "
             f"gornjoj granici {pc(bnd['hi'], 5)}. Cijena: P(povrat ≥ {C.hr_num(ULOG, 0)} €) {pc(p(a, 'ret'), 5)} je na razini "
             f"slučajnog skupa ({pc(rnd['ret'], 5)}).\n")
    L.append(f"Ako vam je povrat uloga važniji od bilo kakvog dobitka, uzmite **B**: P(povrat) {pc(p(b, 'ret'), 5)} "
             f"(+{pp(p(b, 'ret') - p(a, 'ret'))} prema A), ali P(bilo kakav) pada na {pc(p(b, 'any'))} "
             f"({pp(p(b, 'any') - p(a, 'any'))}). C je gotovo isti kao A (P(I–VII) točno na granici, P(bilo kakav) "
             f"{pp(p(FIN['C'], 'any') - p(a, 'any'))}). ")
    if "D" in FIN:
        src = FIN["D"].get("source_variant", "D")
        L.append(f"D (ponderi 0,6/0,3/0,1 normirani) najviše nagrađuje povrat jer on relativno najviše varira, pa je najbolji "
                 f"skup po D-ocjeni došao iz pokretanja varijante {src}"
                 + (" – D je zato isti skup kao B." if src == "B" else ".") +
                 f" Šansa za jackpot je u svim varijantama ista: {C.one_in(p(a, 'jackpot'))}.\n")

    # metoda + provjere
    L.append("## Metoda (sažetak)\n")
    sp = S["sa_params"]
    L.append(f"- Simulirano kaljenje (anneal.c) nad cijelim skupom; potez = zamjena jednog glavnog ili Euro broja u retku "
             f"(i zamjena brojeva između dva retka), Metropolis. Uzorak tijekom pretrage: A/C {sp['fast']['M']} glavnih "
             f"izvlačenja × svih 66 Euro parova (uravnoteženo po brojevima), {sp['fast']['moves']} poteza; "
             f"B/D {sp['ret']['M']} × 66, {sp['ret']['moves']} poteza; P(povrat) i P(I–VII) tijekom pretrage su egzaktni "
             "preko svih izvlačenja. Sve konačne brojke egzaktne preko svih izvlačenja.")
    L.append(f"- Tvrda granica P(bilo kakav) ≥ {C.hr_num(100 * S['config']['CILJ_MIN_BILO_KAKAV_DOBITAK'], 0)} % provjerena "
             "egzaktno; izbor leksikografski s tolerancijom 0,0001 pp; tie-break preimenovanjem brojeva "
             "(najkorišteniji brojevi na 32–50, manje uzastopnih brojeva i nizova), ostalo slučajno iz `secrets`.")
    L.append("- Nije napravljeno u zadanom roku od 20 min: slobodna pretraga (bez ograde) za B i D, egzaktno poliranje i dulje "
             "pretrage za B/D. B/D su imali samo " + str(sp['ret']['moves']) + " poteza po pokretanju i nisu konvergirali: "
             "raniji probni run istog algoritma s 60.000 poteza (results/work/probe_B1_60000_poteza.txt, sjeme nije iz secrets, "
             "pa nije uključen u izbor) dosegao je egzaktno P(povrat) 0,29271 % uz P(bilo kakav) 75,55 %.\n")
    for v in ("A", "A_slobodno", "B", "C", "D"):
        cs = S["candidates"].get(v, [])
        if cs:
            vals = sorted((Fraction(c["any"], T) for c in cs), reverse=True)
            key = {"A": "any", "A_slobodno": "any", "B": "ret", "C": "hi", "D": "score"}[v]
            if key == "score":
                kv = sorted((fr(c["score"]) for c in cs), reverse=True)
                L.append(f"- {v}: {len(cs)} pokretanja; D-ocjena najbolja {C.hr_num(float(kv[0]), 5)}, "
                         f"najlošija {C.hr_num(float(kv[-1]), 5)}")
            else:
                kv = sorted((Fraction(c[key], T) for c in cs), reverse=True)
                ok = sum(1 for c in cs if Fraction(c["any"], T) >= Fraction(str(S['config']['CILJ_MIN_BILO_KAKAV_DOBITAK'])))
                L.append(f"- {v}: {len(cs)} pokretanja ({ok} s P(bilo kakav) ≥ 75 %); {key}: najbolji {pc(kv[0], 5)}, "
                         f"najlošiji {pc(kv[-1], 5)}")
    L.append("")
    L.append("## Provjere\n")
    L.append(f"{len(checks) - nbad}/{len(checks)} provjera prošlo.\n")
    for c in checks:
        if not c["ok"]:
            L.append(f"- **NIJE PROŠLO:** {c['check']} ({c.get('value')})")
    L.append("")
    with open(os.path.join(HERE, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    # ---- xlsx ----
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = "Sazetak"
    ws.append(["mjera"] + VAR + ["A bez ograde", "prosjek 20 slučajnih", "gornja granica"])
    for lab, k, d in rows_def + [("P(I)", "jackpot", 10)]:
        ws.append([lab] + [float(p(FIN[v], k)) for v in VAR] +
                  [float(p(FIN["A_slobodno"], k)) if "A_slobodno" in FIN else None, float(rnd[k]), float(bnd[k])])
    ws.append(["D-ocjena"] + [float(fr(FIN[v]["score"])) for v in VAR] + [None, float(rnd["score"]), 1])
    ws.append([])
    ws.append(["Preporuka", rec])
    ws.append(["D potječe iz varijante", FIN.get("D", {}).get("source_variant", "")])
    ws.append(["Ulog (EUR)", ULOG])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for r in ws.iter_rows(min_row=2, max_row=6, min_col=2):
        for cell in r:
            cell.number_format = "0.000000%"
    for v in VAR + (["A_slobodno"] if "A_slobodno" in FIN else []):
        w = wb.create_sheet(v)
        w.append(["br", "G1", "G2", "G3", "G4", "G5", "E1", "E2"])
        for i, (m, e) in enumerate(sorted(rows_of(FIN[v])), 1):
            w.append([i] + sorted(m) + sorted(e))
        for cell in w[1]:
            cell.font = Font(bold=True)
    wu = wb.create_sheet("Koristenje")
    wu.append(["broj"] + [f"glavni {v}" for v in VAR] + [f"Euro {v}" for v in VAR])
    for n in range(1, 51):
        wu.append([n] + [FIN[v]["dispersion"]["main_usage"][str(n)] if str(n) in FIN[v]["dispersion"]["main_usage"]
                         else FIN[v]["dispersion"]["main_usage"][n] for v in VAR] +
                  [(FIN[v]["dispersion"]["euro_usage"].get(str(n), FIN[v]["dispersion"]["euro_usage"].get(n)) if n <= 12 else None)
                   for v in VAR])
    wc = wb.create_sheet("Provjere")
    wc.append(["provjera", "ok", "vrijednost"])
    for c in checks:
        wc.append([c["check"], "DA" if c["ok"] else "NE", str(c.get("value", ""))])
    wb.save(os.path.join(HERE, "best_set.xlsx"))
    print("report.md i best_set.xlsx zapisani;", f"provjere {len(checks) - nbad}/{len(checks)}", "preporuka", rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
