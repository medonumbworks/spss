#!/usr/bin/env python3
"""provjera.py - kontrole nad joker_povijest.csv (zapisuje provjera.md).

1. neovisni izvori: Joker brojevi iz vijesti i s druge stranice s rezultatima (popis NEOVISNI);
2. isti izvor, druga stranica: Joker sa stranice pojedinog izvlacenja (loto6-/loto7-rezultati(datum))
   usporeden s mjesecnom stranicom, za uzorak izvlacenja (--uzorak, 0 = preskoci);
3. dani izvlacenja (Loto 6: cetvrtak/nedjelja, Loto 7: srijeda/subota) i razmaci veci od 4 dana;
4. ponovljeni Joker brojevi i hi-kvadrat jednolikosti znamenki po mjestima (zdravlje podataka).
Pokretanje:  python3 -I provjera.py [--csv joker_povijest.csv] [--cache DIR] [--uzorak 24]
"""
import argparse
import collections
import csv
import datetime as dt
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://www.lotteryextreme.com/croatia/"
UA = "Mozilla/5.0 (compatible; joker-history)"
# (igra, datum, joker, izvor) - objave koje nisu lotteryextreme
NEOVISNI = [
    ("Loto 6/45", "2026-11-15", "409262", "infodanas.com.hr/loto/joker (izvuceni brojevi 4, 0, 9, 2, 6, 2)"),
    ("Loto 7", "2026-07-22", "924751", "novilist.hr/?p=1725417 (174. kolo igre Joker, listic Loto 7 + Joker, "
                                        "sljedece izvlacenje 23.07.2026.)"),
]
# Joker brojevi iz vijesti izvuceni uz Eurojackpot (utorak/petak) - ne smiju biti u Loto izvlacenjima
EUROJACKPOT_DANI = [
    ("2025-01-07", "840058", "dnevnik.hr (Ivanic-Grad, Eurojackpot + Joker, utorak 7.1.2025.)"),
    ("2025-09-12", "492110", "novilist.hr/?p=1531783 (219. kolo igre Joker, sljedece izvlacenje subota 13.09.2025.)"),
    ("2025-09-26", "358869", "novilist.hr (231. kolo igre Joker, Rijeka; datum izracunat iz rednog broja kola)"),
    ("2026-12-11", None, "glasistre.hr (296. kolo igre Joker, Eurojackpot + Joker, sljedece izvlacenje subota 12.12.)"),
]
KOLA = [("2025-09-12", 219), ("2026-07-22", 174), ("2026-12-11", 296)]
DANI_IGRE = {"Loto 6/45": {3, 6}, "Loto 7": {2, 5}}


def fetch(url, tries=3):
    for a in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return e.code, ""
        except OSError:
            pass
        time.sleep(3 * a)
    return None, ""


def chi2_p(counts):
    """p-vrijednost hi-kvadrat testa jednolikosti (9 stupnjeva slobode), Wilson-Hilferty aproksimacija."""
    n = sum(counts)
    e = n / len(counts)
    x = sum((c - e) ** 2 / e for c in counts)
    k = len(counts) - 1
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / (2 / (9 * k)) ** 0.5
    import math
    return x, 0.5 * math.erfc(z / 2 ** 0.5)


def joker_round(day):
    """Redni broj izvlacenja igre Joker u godini ako se Joker izvlaci svaki dan osim ponedjeljka."""
    d0 = dt.date(day.year, 1, 1)
    return sum(1 for i in range((day - d0).days + 1) if (d0 + dt.timedelta(i)).weekday() != 0)


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(here / "joker_povijest.csv"))
    ap.add_argument("--cache", default=str(here / "build" / "cache"))
    ap.add_argument("--uzorak", type=int, default=24)
    ap.add_argument("--out", default=str(here / "provjera.md"))
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    by = {(r["igra"], r["datum"]): r["joker"] for r in rows}
    allj = collections.defaultdict(list)
    for r in rows:
        allj[r["joker"]].append("%s %s" % (r["igra"], r["datum"]))
    L = ["# Provjera Joker povijesti", "", "Datoteka: `%s`, %d Joker brojeva." % (Path(a.csv).name, len(rows)), ""]
    fails = 0

    L += ["## 1. Neovisni izvori", "", "| Igra | Datum | Joker (izvor) | Joker (tablica) | Rezultat | Izvor |",
          "|---|---|---|---|---|---|"]
    for g, d, j, src in NEOVISNI:
        got = by.get((g, d))
        ok = got == j
        fails += not ok
        L.append("| %s | %s | %s | %s | %s | %s |" % (g, d, j, got or "-", "isto" if ok else "RAZLIKA", src))
    L += ["", "Joker brojevi iz vijesti izvuceni uz Eurojackpot (ocekuje se da ih nema u Loto izvlacenjima):", ""]
    for d, j, src in EUROJACKPOT_DANI:
        if j:
            hit = allj.get(j)
            fails += bool(hit)
            L.append("* %s, Joker %s: %s - %s" % (d, j, "nije u tablici (ispravno)" if not hit else
                                                 "NADJEN u %s" % ", ".join(hit), src))
    L += ["", "Redni brojevi kola igre Joker iz vijesti i brojanje 'svaki dan osim ponedjeljka':", ""]
    for d, k in KOLA:
        c = joker_round(dt.date.fromisoformat(d))
        L.append("* %s: kolo u vijesti %d, izracunato %d (%s)" % (d, k, c, "isto" if c == k else "razlika"))

    L += ["", "## 2. Stranica pojedinog izvlacenja (isti izvor)", ""]
    if a.uzorak:
        cand = [r for r in rows if r["datum"] >= "2023-01-01"]
        random.seed(20261220)
        pick = sorted(random.sample(cand, min(a.uzorak, len(cand))), key=lambda r: (r["datum"], r["igra"]))
        same = diff = none = 0
        cache = Path(a.cache)
        cache.mkdir(parents=True, exist_ok=True)
        for r in pick:
            page = ("loto6-rezultati(%s)" if r["igra"] == "Loto 6/45" else "loto7-rezultati(%s)") % r["datum"]
            f = cache / ("w_%s_%s.html" % ("6" if r["igra"] == "Loto 6/45" else "7", r["datum"]))
            if f.exists():
                text = f.read_text(encoding="utf-8", errors="replace")
            else:
                st, text = fetch(BASE + page)
                if st == 200 and text:
                    f.write_text(text, encoding="utf-8")
                time.sleep(1)
            m = re.search(r"Joker:\s*(\d{6})\b", text or "")
            if not m:
                none += 1
                L.append("* %s %s: stranica izvlacenja bez Jokera ili nedostupna" % (r["igra"], r["datum"]))
            elif m.group(1) == r["joker"]:
                same += 1
            else:
                diff += 1
                fails += 1
                L.append("* %s %s: mjesecna stranica %s, stranica izvlacenja %s - RAZLIKA" % (
                    r["igra"], r["datum"], r["joker"], m.group(1)))
        L.append("Uzorak %d izvlacenja od 2023.: isto %d, razlika %d, bez podatka %d." % (len(pick), same, diff, none))
    else:
        L.append("preskoceno (--uzorak 0)")

    L += ["", "## 3. Dani izvlacenja i redni brojevi kola", "",
          "Kolo (redni broj izvlacenja Lota u godini) mora rasti za 1; rupa znaci izvlacenje koje izvor nema.", ""]
    for g, days in DANI_IGRE.items():
        rs = sorted(((dt.date.fromisoformat(r["datum"]), int(r["kolo_lota"])) for r in rows if r["igra"] == g))
        odd = [d for d, _ in rs if d.weekday() not in days]
        holes = []
        for (d1, k1), (d2, k2) in zip(rs, rs[1:]):
            if d1.year == d2.year and k2 != k1 + 1:
                holes.append("%d. kolo %d. (izmedju %s i %s)" % (k1 + 1, d1.year, d1, d2) if k2 == k1 + 2 else
                             "kola %d-%d %d. (izmedju %s i %s)" % (k1 + 1, k2 - 1, d1.year, d1, d2))
            elif d1.year != d2.year and k2 != 1:
                holes.append("kola 1-%d %d. (prije %s)" % (k2 - 1, d2.year, d2))
        L.append("* %s: %d izvlacenja s Jokerom, %s - %s; izvan uobicajenih dana: %s; izvlacenja kojih nema "
                 "u izvoru: %s" % (g, len(rs), rs[0][0], rs[-1][0], ", ".join(str(d) for d in odd) or "nema",
                                   "; ".join(holes) or "nema"))

    L += ["", "## 4. Ponavljanja i znamenke", ""]
    rep = {k: v for k, v in allj.items() if len(v) > 1}
    n = len(rows)
    expect = n * (n - 1) / 2 / 1e6
    L.append("Isti Joker broj u vise izvlacenja: %d (ocekivano slucajno oko %.2f parova)%s" % (
        len(rep), expect, "".join("\n* %s: %s" % (k, ", ".join(v)) for k, v in sorted(rep.items()))))
    L += ["", "Hi-kvadrat jednolikosti znamenki 0-9 po mjestu (p < 0,001 bi upucivalo na gresku u podacima):", "",
          "| Igra | z1 | z2 | z3 | z4 | z5 | z6 |", "|---|---|---|---|---|---|---|"]
    for g in ["Loto 6/45", "Loto 7", None]:
        sel = [r["joker"] for r in rows if g is None or r["igra"] == g]
        cells = []
        for pos in range(6):
            c = collections.Counter(int(j[pos]) for j in sel)
            x, p = chi2_p([c.get(i, 0) for i in range(10)])
            fails += p < 0.001
            cells.append("p=%.2f" % p)
        L.append("| %s (%d) | %s |" % (g or "Sve", len(sel), " | ".join(cells)))
    L += ["", "Ukupno neispravnih provjera: %d" % fails, ""]
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
