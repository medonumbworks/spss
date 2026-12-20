#!/usr/bin/env python3
"""konacno.py - spaja vec uplacene kombinacije (played.txt) i izabrane (xlsx) u jednu konacnu tablicu.

Pokretanje:  python3 konacno.py --played izbor100/played.txt --nove izbor100/kombinacije.xlsx --dir konacno
             (cijena iz config.py uz --nove, ili --config PUT)
Izlaz u D: kombinacije.xlsx (list "kombinacije": br, B1-B6, max_zajednickih, susjedni, status; bez formula)
i report.md s tocnim vjerojatnostima cijelog portfelja (C evaluator, svih 317.657.340 ishoda), izracunatim
iz zapisane datoteke.  Izlazni kodovi: 0 gotovo; 2 neispravan ulaz; 4 C evaluator; 5 provjera nije prosla.
"""
import argparse
import sys
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import l6
import l6lib as L

STATUS = ("odigrana", "za uplatu")
SINGLE = {"any": 194_130 * L.NBON, "p4": 11_350 * L.NBON, "p5": 235 * L.NBON, "p51": 273, "p6": L.NBON}


def run(played_path, new_path, cfg_path, d):
    try:
        played = L.load_played(played_path)
        new = L.read_combinations_xlsx(new_path)
        cfg, missing = L.load_config(cfg_path)
    except (L.InputError, OSError, KeyError, ValueError) as e:
        raise l6.Stop(2, "NIJE NAPRAVLJENO: %s." % e)
    if cfg is None:
        raise l6.Stop(2, "NIJE NAPRAVLJENO: %s ne postoji (treba CIJENA; zadaj --config)." % cfg_path)
    if missing:
        raise l6.Stop(2, "NIJE NAPRAVLJENO: u %s nisu upisani %s." % (cfg_path, ", ".join(missing)))
    if len(set(played)) != len(played) or len(set(new)) != len(new):
        raise l6.Stop(2, "NIJE NAPRAVLJENO: ista kombinacija vise puta u played.txt ili u %s." % new_path.name)
    dup = set(played) & set(new)
    if dup:
        raise l6.Stop(2, "NIJE NAPRAVLJENO: %d kombinacija je i u played.txt i u %s (npr. %s)."
                      % (len(dup), new_path.name, L.fmt_combo(next(iter(dup)))))
    allc = played + new
    mcs = L.max_common(allc, [])
    rows = [[i + 1] + L.from_mask(m) + [mcs[i], "DA" if L.has_consecutive(m) else "NE", STATUS[i >= len(played)]]
            for i, m in enumerate(allc)]
    d.mkdir(parents=True, exist_ok=True)
    out = d / "kombinacije.xlsx"
    L.write_xlsx(out, "kombinacije", L.XLSX_HEADERS + ["status"], rows)

    # provjera zapisane datoteke i tocne vjerojatnosti iz nje
    back = L.read_combinations_xlsx(out)
    if back != allc:
        raise l6.Stop(5, "GRESKA: zapisana datoteka ne sadrzi iste kombinacije istim redom.")
    try:
        binary = L.ensure_binary(quiet=True)
    except L.EvalError as e:
        raise l6.Stop(4, "NIJE IZRACUNATO: C evaluator se ne moze pokrenuti (%s); %s je zapisan bez vjerojatnosti."
                      % (e, out))
    ok, _, _, _ = l6.phase1(binary)
    if not ok:
        raise l6.Stop(5, "GRESKA: evaluator ne reproducira ocekivane brojeve jedne kombinacije.")
    st = L.eval_sets(binary, [back], detail=False)[0]
    n = len(back)
    bounds = {k: min(L.NOUT, n * SINGLE[k]) for k in SINGLE}
    if any(st[k] > bounds[k] for k in SINGLE) or st["p6"] != L.NBON * n:
        raise l6.Stop(5, "GRESKA: vjerojatnost iznad gornje granice ili P(6) != N/8.145.060.")
    fixed = max(mcs + [0]) <= 3
    if fixed and (st["p5"] != bounds["p5"] or st["p51"] != bounds["p51"]):
        raise l6.Stop(5, "GRESKA: cinjenica 4 (5+ i 5+1 na granici kad nijedan par ne dijeli vise od 3 broja).")

    price = cfg["CIJENA"]
    rep = ["# Loto 6 – konačni popis: %d kombinacija za izvlačenje %s" % (n, L.DRAW_LABEL.replace("nedjelja", "u nedjelju")),
           "",
           "Generirano %s · `kombinacije.xlsx` (list „kombinacije”, bez formula): br 1–%d = već odigrane "
           "(status „odigrana”, %s), br %d–%d = %s (status „za uplatu”, %s)." % (
               datetime.now().strftime("%d.%m.%Y. %H:%M"), len(played), played_path.name, len(played) + 1, n,
               "%d %s" % (len(new), l6.plural_komb(len(new))), new_path.parent.name + "/" + new_path.name),
           "",
           "Ulog za uplatu: %d × %s = %s (cijena iz config.py, nije provjerena na uplatnom mjestu); odigrane: "
           "%d × %s = %s." % (len(new), L.fmt_eur(price), L.fmt_eur(Decimal(len(new)) * price), len(played),
                              L.fmt_eur(price), L.fmt_eur(Decimal(len(played)) * price)),
           "",
           "| Kriterij | Svih %d | Gornja granica (%d) |" % (n, n),
           "|---|---:|---:|"]
    for k, name in l6.CRIT:
        f = L.fmt_odds if k == "p6" else (lambda c: L.fmt_pct(Fraction(c, L.NOUT)))
        rep.append("| %s | %s | %s |" % (name, f(st[k]), f(bounds[k])))
    rep += ["",
            "Napomene:",
            "- Brojke računa C evaluator točno (svih %s ishoda) iz zapisane datoteke `kombinacije.xlsx`."
            % L.fmt_int(L.NOUT),
            "- Najviše zajedničkih brojeva između dviju kombinacija: %d (stupac max_zajednickih)%s." % (
                max(mcs + [0]), "; zato su P(5+) i P(5+1 ili bolje) na gornjoj granici" if fixed else ""),
            "- Sve kombinacije pojedinačno su jednako vjerojatne; P(6) = %d/8.145.060." % n,
            "- Nakon izvlačenja: `python3 check.py B1 B2 B3 B4 B5 B6 DOPUNSKI --dir %s` provjeri svih %d." % (d.name, n)]
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    l6.say("Zapisano: %s (%d kombinacija: %d %s, %d %s), %s" % (out, n, len(played), STATUS[0], len(new), STATUS[1],
                                                               d / "report.md"))
    for k, name in l6.CRIT:
        l6.say("  %-22s %s" % (name, L.fmt_odds(st[k]) if k == "p6" else L.fmt_pct(Fraction(st[k], L.NOUT))))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Loto 6: konacna tablica (uplacene + izabrane kombinacije)")
    ap.add_argument("--played", required=True, help="played.txt s vec uplacenim kombinacijama")
    ap.add_argument("--nove", required=True, help="xlsx s izabranim kombinacijama (list 'kombinacije')")
    ap.add_argument("--config", help="config.py s CIJENA (zadano: config.py uz --nove)")
    ap.add_argument("--dir", required=True, help="izlazni direktorij")
    args = ap.parse_args(argv)
    new_path = Path(args.nove).resolve()
    cfg_path = Path(args.config).resolve() if args.config else new_path.parent / "config.py"
    try:
        return run(Path(args.played).resolve(), new_path, cfg_path, Path(args.dir).resolve())
    except l6.Stop as e:
        l6.say(e.msg)
        return e.code
    except L.EvalError as e:
        l6.say("NIJE IZRACUNATO: %s." % e)
        return 4


if __name__ == "__main__":
    sys.exit(main())
