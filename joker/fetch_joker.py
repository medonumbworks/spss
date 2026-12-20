#!/usr/bin/env python3
"""fetch_joker.py - povijest izvucenih Joker brojeva Hrvatske lutrije (Loto 6/45 i Loto 7).

Joker se u Hrvatskoj igra samo uz Loto 6/45 i Loto 7 (prije Loto 7/39); svako izvlacenje Lota
ima svoj Joker broj od 6 znamenki. Eurojackpot, Sve ili nista, Bingo i Keno nemaju Joker.

Izvor: www.lotteryextreme.com, mjesecne stranice rezultata (Loto 6 od 1993-01, Loto 7 od 1991-10).
Sluzbena stranica www.lutrija.hr odbija automatski pristup (Incapsula, HTTP 403), pa se ne koristi.
Stranice se spremaju u --cache i ne preuzimaju ponovno (osim zadnja dva mjeseca); --offline koristi
samo cache.

Pokretanje:  python3 -I fetch_joker.py [--cache DIR] [--outdir DIR] [--offline] [--delay S]

Zapisuje u --outdir: joker_povijest.csv i .xlsx (svi Joker brojevi), sva_loto_izvlacenja.csv (sva Loto
izvlacenja iz arhive, s Jokerom gdje ga izvor ima) i sazetak.json (pokrivenost, rupe, problemi).

Pravila (nista se ne pogada ni ne popravlja):
* Joker se prihvaca samo ako je tocno 6 znamenki (vodece nule ostaju, npr. 069328);
  sve drugo sto izvor ima u polju Joker (prazno, "A", "B", "[6]" ...) znaci "nema podatka";
* glavni brojevi su ispravni samo kao 6 razlicitih 1-45 (Loto 6/45) odnosno 7 razlicitih 1-39 / 1-35
  (Loto 7), dopunski samo kao jedan broj u istom rasponu koji nije medu glavnima; neispravan zapis
  glavnih brojeva ili dopunskog se ne popravlja nego ostaje prazan, uz napomenu, a Joker tog
  izvlacenja vrijedi ako je sam ispravan;
* jedina iznimka: kad je polje Joker prazno, a na mjestu dopunskog broja stoji sesteroznamenkasti
  broj (pomaknut zapis u izvoru), taj se broj uzima kao Joker s napomenom "nepotvrdjeno";
* dva razlicita zapisa za isti datum iste igre: izvlacenje se izostavlja i ispisuje.
Samo standardna biblioteka (+ openpyxl ako postoji, za .xlsx).
"""
import argparse
import collections
import csv
import datetime as dt
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.lotteryextreme.com/croatia/"
UA = "Mozilla/5.0 (compatible; joker-history)"
GAMES = {
    # kljuc: (stranica, prvi mjesec arhive, oznaka u izvoru, broj glavnih brojeva)
    "loto6": ("loto6od45-results", (1993, 1), "loto 6", 6),
    "loto7": ("loto7-results", (1991, 10), "loto 7", 7),
}
DANI = ["ponedjeljak", "utorak", "srijeda", "cetvrtak", "petak", "subota", "nedjelja"]

ROW_SPLIT = re.compile(r"<tr class='cy'>", re.I)
HEAD_RE = re.compile(r"<td class='cx'>\s*(?P<game>[^<&]*?)\s*&nbsp;\s*(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4})"
                     r"[^(<]*\((?P<no>\d+)\)", re.I)
UL_RE = re.compile(r"<ul class='displayball'[^>]*>(?P<ul>.*?)</ul>", re.I | re.S)
JOKER_RE = re.compile(r"Joker:\s*(?P<j>[^<]*?)\s*</p>", re.I)


def fetch(url, data=None, tries=4):
    body = urllib.parse.urlencode(data).encode() if data else None
    err = None
    for a in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return e.code, b""
            err = e
        except OSError as e:
            err = e
        time.sleep(3 * a)
    raise RuntimeError("%s: %s" % (url, err))


def months(first, last):
    y, m = first
    while (y, m) <= last:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def parse_month(text):
    """Redovi tablice mjesecne stranice: dict(datum, kolo, igra, glavni, dopunski, joker_sirovo)."""
    out = []
    t0 = text.find("<TABLE class='results3'")
    if t0 < 0:
        return out
    t1 = text.find("</TABLE>", t0)
    table = text[t0:t1 if t1 > 0 else len(text)]
    for chunk in ROW_SPLIT.split(table)[1:]:
        h = HEAD_RE.search(chunk)
        if not h:
            continue
        ul = UL_RE.search(chunk)
        main, bon_raw = [], []
        if ul:
            parts = re.split(r'(?i)<li class="dbx">', ul.group("ul"))
            main = [int(x) for x in re.findall(r"(?i)<li>\s*(\d+)", parts[0])]
            if len(parts) > 1:
                bon_raw = re.findall(r"(?i)<li>\s*(\d+)", parts[1])
        bon = [int(x) for x in bon_raw]
        j = JOKER_RE.search(chunk)
        out.append({
            "datum": dt.date(int(h.group("y")), int(h.group("m")), int(h.group("d"))),
            "kolo": int(h.group("no")),
            "igra_izvor": h.group("game").strip(),
            "glavni": main,
            "dopunski": bon,
            "dopunski_sirovo": bon_raw,
            "joker_sirovo": j.group("j").strip() if j else None,
        })
    return out


def game_label(key, day, end_739):
    """Loto 7/39 do zadnjeg izvlacenja s brojem vecim od 35 (end_739), poslije toga Loto 7 (7/35)."""
    if key == "loto6":
        return "Loto 6/45"
    return "Loto 7/39" if end_739 is not None and day <= end_739 else "Loto 7"


def valid_main(key, main):
    n = GAMES[key][3]
    top = 45 if key == "loto6" else 39
    return len(main) == n and len(set(main)) == n and all(1 <= x <= top for x in main)


def valid_bonus(key, main, bon):
    top = 45 if key == "loto6" else 39
    return len(bon) == 1 and 1 <= bon[0] <= top and bon[0] not in main


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Povijest Joker brojeva (Loto 6/45, Loto 7)")
    ap.add_argument("--cache", default=str(here / "build" / "cache"))
    ap.add_argument("--outdir", default=str(here))
    ap.add_argument("--offline", action="store_true", help="samo stranice iz cachea")
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--until", default=None, help="zadnji mjesec YYYY-MM (zadano: tekuci)")
    a = ap.parse_args(argv)
    cache, outdir = Path(a.cache), Path(a.outdir)
    cache.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    last = tuple(int(x) for x in a.until.split("-")) if a.until else (today.year, today.month)
    recent = {last, (last[0] - 1, 12) if last[1] == 1 else (last[0], last[1] - 1)}

    records, problems, coverage = [], [], {}
    for key, (page, first, src_name, _) in GAMES.items():
        rows, missing_pages, foreign = [], [], 0
        for y, m in months(first, last):
            f = cache / ("%s_%04d-%02d.html" % (key, y, m))
            if not a.offline and (not f.exists() or (y, m) in recent):
                st, body = fetch(BASE + page, {"mode": "month", "year_month": "%04d-%02d" % (y, m)})
                if st == 200 and body:
                    f.write_bytes(body)
                time.sleep(a.delay)
            if not f.exists():
                missing_pages.append("%04d-%02d" % (y, m))
                continue
            for r in parse_month(f.read_text(encoding="utf-8", errors="replace")):
                if (r["datum"].year, r["datum"].month) != (y, m):
                    foreign += 1
                    continue
                rows.append(r)
        by_day, dup = {}, set()
        for r in rows:
            d = r["datum"]
            if d in by_day:
                o = by_day[d]
                if (o["glavni"], o["dopunski"], o["joker_sirovo"]) != (r["glavni"], r["dopunski"], r["joker_sirovo"]):
                    dup.add(d)
                continue
            by_day[d] = r
        n_draws = n_joker = 0
        raw_other = collections.Counter()
        end_739 = None
        if key == "loto7":
            end_739 = max((d for d, r in by_day.items() if d not in dup and valid_main(key, r["glavni"])
                           and max(r["glavni"] + r["dopunski"]) > 35), default=None)
        coverage_739 = str(end_739) if end_739 else None
        for d in sorted(by_day):
            r = by_day[d]
            if d in dup:
                problems.append("%s %s: dva razlicita zapisa za isti datum - izostavljeno" % (key, d))
                continue
            if not r["igra_izvor"].lower().startswith(src_name):
                problems.append("%s %s (%d. kolo): nepoznata igra u izvoru (%s) - izostavljeno" % (
                    key, d, r["kolo"], r["igra_izvor"]))
                continue
            n_draws += 1
            notes = []
            main_ok = valid_main(key, r["glavni"])
            bon_ok = main_ok and valid_bonus(key, r["glavni"], r["dopunski"])
            jr = r["joker_sirovo"] or ""
            joker = jr if re.fullmatch(r"\d{6}", jr) else None
            braw = r["dopunski_sirovo"]
            if not joker and len(braw) == 1 and re.fullmatch(r"\d{6}", braw[0]) and main_ok:
                joker = braw[0]
                notes.append("polje Joker u izvoru prazno ('%s'), broj %s stoji na mjestu dopunskog broja - "
                             "vjerojatno Joker, nepotvrdjeno" % (jr, joker))
            if not main_ok:
                notes.append("glavni brojevi u izvoru %s" % (
                    "nedostaju" if not r["glavni"] else "neispravni (%s)" % " ".join(map(str, r["glavni"]))))
            elif not bon_ok and not notes and r["dopunski"]:
                notes.append("dopunski broj u izvoru neispravan (%s)" % " ".join(braw))
            if notes:
                problems.append("%s %s (%d. kolo): %s" % (key, d, r["kolo"], "; ".join(notes)))
            if joker:
                n_joker += 1
            elif jr:
                raw_other[jr] += 1
            records.append({
                "igra": game_label(key, d, end_739), "kljuc": key, "datum": d, "kolo": r["kolo"],
                "glavni": sorted(r["glavni"]) if main_ok else None,
                "dopunski": r["dopunski"][0] if bon_ok else None,
                "joker": joker, "joker_sirovo": jr, "napomena": "; ".join(notes),
            })
        jdays = [x["datum"] for x in records if x["kljuc"] == key and x["joker"]]
        coverage[key] = {
            "stranica": BASE + page, "mjeseci": len(list(months(first, last))),
            "mjeseci_bez_stranice": missing_pages, "redova_drugog_mjeseca": foreign,
            "izvlacenja": n_draws,
            "prvo_izvlacenje": str(min(by_day)) if by_day else None,
            "zadnje_izvlacenje": str(max(by_day)) if by_day else None,
            "s_jokerom": n_joker,
            "prvi_joker": str(min(jdays)) if jdays else None,
            "zadnji_joker": str(max(jdays)) if jdays else None,
            "ostale_vrijednosti_polja_joker": dict(raw_other.most_common()),
        }
        if key == "loto7":
            coverage[key]["zadnje_izvlacenje_7od39"] = coverage_739

    records.sort(key=lambda x: (x["datum"], x["kljuc"]))
    jok = [x for x in records if x["joker"]]

    # izvlacenja bez Jokera nakon prvog Jokera iste igre (rupe u izvoru)
    gaps = []
    for key in GAMES:
        fj = coverage[key]["prvi_joker"]
        if not fj:
            continue
        for x in records:
            if x["kljuc"] == key and str(x["datum"]) >= fj and not x["joker"]:
                gaps.append(x)
    for key in GAMES:
        coverage[key]["bez_jokera_nakon_prvog_jokera"] = [str(x["datum"]) for x in gaps if x["kljuc"] == key]
        # izvlacenja kojih u izvoru uopce nema: rupa u rednom broju kola (kolo raste za 1, svake godine od 1)
        fj = coverage[key]["prvi_joker"]
        seq = [(x["datum"], x["kolo"]) for x in records if x["kljuc"] == key and fj and str(x["datum"]) >= fj]
        holes = []
        for (d1, k1), (d2, k2) in zip(seq, seq[1:]):
            if d1.year == d2.year and k2 > k1 + 1:
                holes += ["%d. kolo %d. (izmedju %s i %s)" % (k, d1.year, d1, d2) for k in range(k1 + 1, k2)]
            elif d1.year != d2.year and k2 > 1:
                holes += ["%d. kolo %d. (prije %s)" % (k, d2.year, d2) for k in range(1, k2)]
        coverage[key]["izvlacenja_kojih_nema_u_izvoru"] = holes

    # isti Joker u dva izvlacenja (moguca greska prepisivanja u izvoru)
    seen = collections.defaultdict(list)
    for x in jok:
        seen[x["joker"]].append("%s %s" % (x["igra"], x["datum"]))
    repeats = {k: v for k, v in seen.items() if len(v) > 1}

    with open(outdir / "joker_povijest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["igra", "datum", "dan", "kolo_lota", "joker", "z1", "z2", "z3", "z4", "z5", "z6", "napomena"])
        for x in jok:
            w.writerow([x["igra"], x["datum"].isoformat(), DANI[x["datum"].weekday()], x["kolo"], x["joker"]]
                       + list(x["joker"]) + [x["napomena"]])
    with open(outdir / "sva_loto_izvlacenja.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["igra", "datum", "dan", "kolo_lota", "glavni_brojevi", "dopunski", "joker", "joker_u_izvoru",
                    "napomena"])
        for x in records:
            w.writerow([x["igra"], x["datum"].isoformat(), DANI[x["datum"].weekday()], x["kolo"],
                        " ".join(map(str, x["glavni"])) if x["glavni"] else "",
                        "" if x["dopunski"] is None else x["dopunski"],
                        x["joker"] or "", x["joker_sirovo"] if not x["joker"] else "", x["napomena"]])

    summary = {
        "izvor": "www.lotteryextreme.com (mjesecne stranice rezultata)",
        "preuzeto": today.isoformat(),
        "igre": coverage,
        "joker_brojeva_ukupno": len(jok),
        "isti_joker_vise_puta": repeats,
        "problemi": problems,
    }
    (outdir / "sazetak.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    try:
        import openpyxl
        from openpyxl.styles import Font
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Svi Joker brojevi"
        sheets = [(ws, None), (wb.create_sheet("Loto 6-45"), "loto6"), (wb.create_sheet("Loto 7"), "loto7")]
        for s, key in sheets:
            s.append(["Igra", "Datum", "Dan", "Kolo Lota", "Joker", "Napomena"])
            for c in s[1]:
                c.font = Font(bold=True)
            for x in jok:
                if key is None or x["kljuc"] == key:
                    s.append([x["igra"], x["datum"], DANI[x["datum"].weekday()], x["kolo"], x["joker"],
                              x["napomena"]])
            for row in s.iter_rows(min_row=2, min_col=2, max_col=2):
                row[0].number_format = "DD.MM.YYYY"
            for row in s.iter_rows(min_row=2, min_col=5, max_col=5):
                row[0].number_format = "@"
            s.column_dimensions["A"].width = 12
            s.column_dimensions["B"].width = 12
            s.column_dimensions["C"].width = 12
            s.freeze_panes = "A2"
        st = wb.create_sheet("Pokrivenost")
        st.append(["Igra", "Izvlacenja u arhivi", "Prvo izvlacenje", "Zadnje izvlacenje", "S Joker brojem",
                   "Prvi Joker u izvoru", "Zadnji Joker", "Bez Jokera nakon prvog",
                   "Izvlacenja kojih nema u izvoru (nakon prvog Jokera)"])
        for c in st[1]:
            c.font = Font(bold=True)
        for key, c in coverage.items():
            st.append([{"loto6": "Loto 6/45", "loto7": "Loto 7 (7/39 i 7/35)"}[key], c["izvlacenja"],
                       c["prvo_izvlacenje"], c["zadnje_izvlacenje"], c["s_jokerom"], c["prvi_joker"],
                       c["zadnji_joker"], len(c["bez_jokera_nakon_prvog_jokera"]),
                       "; ".join(c["izvlacenja_kojih_nema_u_izvoru"]) or "nema"])
        st.append([])
        for line in [
            "Izvor: www.lotteryextreme.com (mjesecne stranice rezultata); sluzbena www.lutrija.hr odbija "
            "automatski pristup (HTTP 403).",
            "Joker se izvlaci svaki dan osim ponedjeljka: uz Loto 7 (srijeda, subota), Loto 6/45 (cetvrtak, "
            "nedjelja) i Eurojackpot (utorak, petak).",
            "Joker brojevi izvuceni uz Eurojackpot NISU u ovoj tablici: nijedan dostupan izvor ih nema.",
            "Za Loto izvlacenja prije prvog Jokera izvor nema Joker broj (polje prazno ili 'A', 'B', '[6]').",
            "Kolo Lota = redni broj izvlacenja Lota u godini (nije redni broj kola igre Joker).",
        ]:
            st.append([line])
        wb.save(outdir / "joker_povijest.xlsx")
    except ImportError:
        print("openpyxl nije instaliran - .xlsx nije zapisan")

    for key, c in coverage.items():
        print("%s: %d izvlacenja (%s - %s), s Jokerom %d (%s - %s), bez Jokera nakon prvog: %d, "
              "izvlacenja kojih nema u izvoru: %s, mjeseci bez stranice: %d, ostalo u polju Joker: %s" % (
                  key, c["izvlacenja"], c["prvo_izvlacenje"], c["zadnje_izvlacenje"], c["s_jokerom"],
                  c["prvi_joker"], c["zadnji_joker"], len(c["bez_jokera_nakon_prvog_jokera"]),
                  "; ".join(c["izvlacenja_kojih_nema_u_izvoru"]) or "nema",
                  len(c["mjeseci_bez_stranice"]), c["ostale_vrijednosti_polja_joker"]))
    print("Joker brojeva ukupno: %d; isti Joker vise puta: %d; problema: %d" % (
        len(jok), len(repeats), len(problems)))
    for p in problems[:40]:
        print("  " + p)
    if len(problems) > 40:
        print("  ... jos %d" % (len(problems) - 40))
    return 0


if __name__ == "__main__":
    sys.exit(main())
