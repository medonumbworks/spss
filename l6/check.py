#!/usr/bin/env python3
"""check.py - provjera nakon izvlacenja Loto 6.

Pokretanje:  python3 check.py B1 B2 B3 B4 B5 B6 DOPUNSKI   [--dir D]
             python3 check.py                             (pita za brojeve)
Za svaku kombinaciju iz played.txt i iz kombinacije.xlsx ispisuje pogotke, razred i dobitak
prema prizes.csv, te ukupni dobitak.
"""
import argparse
import re
import sys
from decimal import Decimal
from pathlib import Path

import l6lib as L


def parse_draw(nums):
    if len(nums) != L.KK + 1:
        raise L.InputError("treba %d brojeva: %d izvucenih i dopunski (dobiveno %d)" % (L.KK + 1, L.KK, len(nums)))
    main, bonus = nums[:L.KK], nums[L.KK]
    if any(not 1 <= x <= L.NN for x in nums):
        raise L.InputError("brojevi moraju biti 1-%d" % L.NN)
    if len(set(main)) != L.KK:
        raise L.InputError("%d izvucenih brojeva mora biti razlicito" % L.KK)
    if bonus in main:
        raise L.InputError("dopunski broj ne smije biti medu %d izvucenih" % L.KK)
    return L.to_mask(main), bonus


def money(cents):
    return L.fmt_eur(Decimal(cents) / 100)


def report(d, draw, bonus, out=print):
    amounts, note = None, ""
    pz = d / "prizes.csv"
    if pz.exists():
        try:
            amounts, msgs = L.load_prizes(pz)
            if msgs:
                note = msgs[0]
        except L.InputError as e:
            note = str(e)
    else:
        note = "prizes.csv ne postoji"
    groups = []
    pl = d / "played.txt"
    if pl.exists():
        groups.append(("played.txt", L.load_played(pl)))
    kx = d / "kombinacije.xlsx"
    if kx.exists():
        groups.append(("kombinacije.xlsx", L.read_combinations_xlsx(kx)))
    out("Izvlacenje: %s + dopunski %02d" % (L.fmt_combo(draw), bonus))
    if not groups or not any(g for _, g in groups):
        out("Nema kombinacija za provjeru (played.txt i kombinacije.xlsx su prazni ili ne postoje).")
        return {"winning": 0, "total": 0 if amounts else None, "rows": []}
    total, winning, rows = 0, 0, []
    for name, combos in groups:
        out("%s (%d):" % (name, len(combos)))
        sub = 0
        for i, t in enumerate(combos, 1):
            k = L.popcount(t & draw)
            plus = (t >> (bonus - 1)) & 1 == 1
            cls = L.classify(t, draw, bonus)
            prize = amounts[cls] if (amounts and cls) else 0
            winning += cls is not None
            sub += prize
            rows.append((name, i, t, k, plus, cls, prize if amounts else None))
            out("  %3d) %s   pogodaka %d   dopunski %s   razred %-4s   dobitak %s"
                % (i, L.fmt_combo(t), k, "DA" if plus else "NE", cls or "-",
                   money(prize) if amounts else "nepoznat"))
        if amounts:
            out("      ukupno %s: %s" % (name, money(sub)))
        total += sub
    if amounts:
        out("UKUPNO: dobitnih kombinacija %d, ukupni dobitak %s (iznosi iz prizes.csv su prosjeci; stvarne "
            "isplate su parimutuelne i objavljuje ih lutrija)." % (winning, money(total)))
    else:
        out("UKUPNO: dobitnih kombinacija %d; iznos nepoznat (%s)." % (winning, note or "nema iznosa"))
    return {"winning": winning, "total": total if amounts else None, "rows": rows}


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description="Provjera kombinacija nakon izvlacenja Loto 6")
    ap.add_argument("brojevi", nargs="*", help="6 izvucenih brojeva i dopunski")
    ap.add_argument("--dir", default=str(L.PROJECT_DIR), help="direktorij s played.txt, kombinacije.xlsx, prizes.csv")
    args = ap.parse_args(argv)
    try:
        raw = args.brojevi
        if not raw:
            raw = re.split(r"[\s,;]+", input("Upisite 6 izvucenih brojeva i dopunski (7 brojeva): ").strip())
        nums = [int(x) for x in raw if x]
        draw, bonus = parse_draw(nums)
        report(Path(args.dir), draw, bonus)
    except ValueError:
        print("GRESKA: brojevi moraju biti cijeli brojevi")
        return 2
    except L.InputError as e:
        print("GRESKA:", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
