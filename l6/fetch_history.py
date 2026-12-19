#!/usr/bin/env python3
"""fetch_history.py - preuzima arhivu izvlacenja Loto 6 i zapisuje history.csv (samo igra 6/45 + dopunski).

Izvor: www.lotteryextreme.com, mjesecne stranice rezultata "loto6od45-results" (sluzbena stranica
lutrija.hr ne dopusta automatsko preuzimanje). Stranice se spremaju u --cache i ne preuzimaju ponovno
(osim zadnja dva mjeseca); --offline koristi samo cache.

Pokretanje:  python3 -I fetch_history.py [--cache DIR] [--out history.csv] [--offline] [--from YYYY-MM]

Pravila:
* izvlacenje se prihvaca samo s tocno 6 razlicitih brojeva 1-45 i dopunskim 1-45 koji nije medu njima;
* svaki zapis provjerava se zasebno; zapisi bez dopunskog broja (u izvoru do 05.03.1995.) i pojedinacni
  zapisi s brojem > 45 (greska izvora, npr. 28.08.2011 s brojem 46) se izbacuju;
* ako zapisa s brojem > 45 ima u bloku (barem 5 od 20 uzastopnih), arhiva vjerojatno sadrzi drugu
  igru: tada se history.csv ne zapisuje i program staje (granica igre se ne pogada);
* neispravni redovi i duplikati datuma se izbacuju i ispisuju, nista se ne pogada ni ne popravlja.
Samo standardna biblioteka i bez uvoza l6lib, pa se moze pokretati s python3 -I.
"""
import argparse
import csv
import datetime as dt
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.lotteryextreme.com/croatia/"
FIRST_MONTH = (1991, 10)
UA = "Mozilla/5.0 (compatible; l6-history)"
KK, TOP = 6, 45

# "<td class='cx'>Loto 6  &nbsp; 03.12.2026 Thursday  (97) &nbsp; <a ...>Winners</a></tr><TR>...<ul>...</ul>"
ROW_RE = re.compile(r"<td class='cx'>\s*(?P<game>[^<&]*?)\s*&nbsp;\s*(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4})"
                    r"\s*(?:[A-Za-z]+\s*)?\((?P<no>\d+)\)(?P<rest>.*?)</ul>", re.S | re.I)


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


def months(start, until):
    y, m = start
    while (y, m) <= until:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def parse_month(text):
    """Redovi s mjesecne stranice: (datum, broj izvlacenja, oznaka igre, glavni brojevi, dopunski)."""
    out = []
    for m in ROW_RE.finditer(text):
        rest = m.group("rest")
        ul = rest[rest.lower().find("<ul"):]
        parts = re.split(r'(?i)<li class="dbx">', ul)
        main = [int(x) for x in re.findall(r"(?i)<li>\s*(\d+)", parts[0])]
        bon = [int(x) for x in re.findall(r"(?i)<li>\s*(\d+)", parts[1])] if len(parts) > 1 else []
        day = dt.date(int(m.group("y")), int(m.group("m")), int(m.group("d")))
        out.append((day, int(m.group("no")), m.group("game").strip(), main, bon))
    return out


def valid(main, bon, top=TOP):
    return (len(main) == KK and len(set(main)) == KK and all(1 <= x <= top for x in main)
            and len(bon) == 1 and 1 <= bon[0] <= top and bon[0] not in main)


def high_records(days, by_day, window=20, need=5):
    """Zapisi s brojem > 45 i je li ih negdje gusto (barem `need` medu `window` uzastopnih uvjerljivih
    zapisa; u igri 6/49 broj > 45 ima ~42 % izvlacenja). Vraca (datumi, gusto)."""
    def plausible(mn, bn):
        return len(mn) == KK and len(set(mn)) == KK and len(bn) <= 1 and all(1 <= x <= 90 for x in mn + bn)
    pdays = [d for d in days if plausible(by_day[d][3], by_day[d][4])]
    flags = [max(by_day[d][3] + by_day[d][4]) > TOP for d in pdays]
    dense = any(sum(flags[i:i + window]) >= need for i in range(max(1, len(flags) - window + 1)))
    return [d for d, f in zip(pdays, flags) if f], dense


def summarize(days, limit=6):
    s = [str(d) for d in days]
    return ", ".join(s) if len(s) <= limit else ", ".join(s[:3] + ["..."] + s[-3:])


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Arhiva izvlacenja Loto 6 -> history.csv")
    ap.add_argument("--cache", default=str(here / "build" / "lex_cache"))
    ap.add_argument("--out", default=str(here / "history.csv"))
    ap.add_argument("--offline", action="store_true", help="samo stranice iz cachea")
    ap.add_argument("--from", dest="start", default="%04d-%02d" % FIRST_MONTH, help="prvi mjesec (YYYY-MM)")
    ap.add_argument("--delay", type=float, default=1.0)
    a = ap.parse_args(argv)
    start = tuple(int(x) for x in a.start.split("-"))
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    recent = {(today.year, today.month)}
    recent.add((today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1))

    rows, missing, n_months = [], [], 0
    for y, m in months(start, (today.year, today.month)):
        n_months += 1
        f = cache / ("m_%04d-%02d.html" % (y, m))
        if not a.offline and (not f.exists() or (y, m) in recent):
            st, body = fetch(BASE + "loto6od45-results", {"mode": "month", "year_month": "%04d-%02d" % (y, m)})
            if st == 200 and body:
                f.write_bytes(body)
            time.sleep(a.delay)
        if not f.exists():
            missing.append("%04d-%02d" % (y, m))
            continue
        rows += [r for r in parse_month(f.read_text(encoding="utf-8", errors="replace"))
                 if r[2].lower().startswith("loto 6")]

    by_day, dups = {}, []
    for r in rows:
        if r[0] in by_day:
            if (r[3], r[4]) != (by_day[r[0]][3], by_day[r[0]][4]):
                dups.append(r[0])
            continue
        by_day[r[0]] = r
    days = sorted(by_day)
    if not days:
        print("Nema nijednog izvlacenja (cache prazan?).")
        return 2

    high, dense = high_records(days, by_day)
    if dense:
        print("STOP: zapisa s brojem > 45 ima u bloku (%d, %s): arhiva vjerojatno sadrzi drugu igru. "
              "history.csv nije zapisan; granicu igre treba utvrditi rucno (--from)." % (len(high), summarize(high)))
        return 2
    dup_set = set(dups)
    good = [d for d in days if valid(by_day[d][3], by_day[d][4]) and d not in dup_set]
    bad = [d for d in days if not valid(by_day[d][3], by_day[d][4])]
    if not good:
        print("Nema nijednog ispravnog izvlacenja igre 6/45 s dopunskim.")
        return 2

    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["datum"] + ["b%d" % i for i in range(1, KK + 1)] + ["dopunski"])
        for d in good:
            w.writerow([d.isoformat()] + sorted(by_day[d][3]) + by_day[d][4])

    print("Arhiva: %d izvlacenja Loto 6, %s - %s (%d mjeseci, bez stranice: %s)" % (
        len(days), days[0], days[-1], n_months,
        "%d (%s%s)" % (len(missing), ", ".join(missing[:5]), ", ..." if len(missing) > 5 else "") if missing
        else "nema"))
    print("Zapisa s brojem > 45: %d%s" % (len(high), " (%s) - pojedinacne greske izvora, ne druga igra"
                                          % summarize(high) if high else ""))
    nobon = [d for d in bad if not by_day[d][4] and len(set(by_day[d][3])) == len(by_day[d][3]) == KK
             and all(1 <= x <= TOP for x in by_day[d][3])]
    other = [d for d in bad if d not in set(nobon)]
    if nobon:
        print("  izbaceno %d izvlacenja bez dopunskog broja u izvoru (%s)" % (len(nobon), summarize(nobon)))
    for d in other[:20]:
        _, no, game, mn, bn = by_day[d]
        print("  izbaceno %s (%d. kolo): brojevi %s, dopunski %s - neispravan zapis u izvoru" % (
            d, no, mn or "-", bn or "-"))
    if len(other) > 20:
        print("  ... ukupno izbaceno neispravnih zapisa: %d (%s)" % (len(other), summarize(other)))
    for d in dups:
        print("  izbaceno %s: dva razlicita zapisa za isti datum" % d)
    print("Zapisano %d izvlacenja 6/45 + dopunski u %s (%s - %s)" % (len(good), a.out, good[0], good[-1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
