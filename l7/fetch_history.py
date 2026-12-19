#!/usr/bin/env python3
"""fetch_history.py - preuzima arhivu izvlacenja Loto 7 i zapisuje history.csv (samo igra 7/35 + dopunski).

Izvor: www.lotteryextreme.com, mjesecne stranice rezultata od 1991-10 (sluzbena stranica lutrija.hr ne
dopusta automatsko preuzimanje). Uz --payouts preuzima i stranicu svakog izvlacenja s brojem dobitnika i
isplatom po dobitniku za svaki razred. Stranice se spremaju u --cache i ne preuzimaju ponovno
(osim zadnja dva mjeseca); --offline koristi samo cache.

Pokretanje:  python3 fetch_history.py [--cache DIR] [--out history.csv] [--payouts payouts.csv] [--offline]

Pravila:
* izvlacenje se prihvaca samo s tocno 7 razlicitih brojeva 1-35 i dopunskim 1-35 koji nije medu njima;
* igra 7/35 s dopunskim pocinje prvim izvlacenjem nakon zadnjeg izvlacenja s brojem vecim od 35
  (stara igra 7/39); ranija izvlacenja su druga igra i ne ulaze u history.csv;
* neispravni redovi i duplikati datuma se izbacuju i ispisuju, nista se ne pogada ni ne popravlja.
Samo standardna biblioteka i bez uvoza l7lib, pa se moze pokretati s python3 -I.
"""
import argparse
import csv
import datetime as dt
import html
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.lotteryextreme.com/croatia/"
FIRST_MONTH = (1991, 10)
UA = "Mozilla/5.0 (compatible; l7-history)"
CLASSES = ["7", "6+1", "6", "5+1", "5", "4+1", "4", "3+1", "0+1"]
COMMON = ("4", "3+1", "0+1")

ROW_RE = re.compile(r"<td class='cx'>\s*(?P<game>[^<&]*?)\s*&nbsp;\s*(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4})"
                    r"\s*\((?P<no>\d+)\)(?P<rest>.*?)</ul>", re.S | re.I)
PAY_RE = re.compile(r"Match\s+(7|6\+1|6|5\+1|5|4\+1|4|3\+1|0\+1)\s+([\d.]+)\s+([\d.]+,\d{2})\s*€")


def fetch(url, data=None, tries=4):
    body = urllib.parse.urlencode(data).encode() if data else None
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


def months(until):
    y, m = FIRST_MONTH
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


def parse_payouts(text, day):
    """{razred: (dobitnika, isplata u centima)} ili None ako stranica nije za trazeni datum."""
    t = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))
    if ("Loto 7 %s" % day.strftime("%d.%m.%Y")) not in t:
        return None
    res = {}
    for c, n, eur in PAY_RE.findall(t):
        if c not in res:
            res[c] = (int(n.replace(".", "")), int(eur.replace(".", "").replace(",", "")))
    if len(res) != len(CLASSES):
        return None
    # razredi 4, 3+1 i 0+1 imaju u svakom stvarnom izvlacenju tisuce dobitnika; 0 = prazan zapis izvora
    if any(res[c][0] == 0 for c in COMMON):
        return None
    return res


def valid(main, bon, top):
    return (len(main) == 7 and len(set(main)) == 7 and all(1 <= x <= top for x in main)
            and len(bon) == 1 and 1 <= bon[0] <= top and bon[0] not in main)


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Arhiva izvlacenja Loto 7 -> history.csv")
    ap.add_argument("--cache", default=str(here / "build" / "lex_cache"))
    ap.add_argument("--out", default=str(here / "history.csv"))
    ap.add_argument("--payouts", default=None, help="i isplate po izvlacenju (npr. payouts.csv)")
    ap.add_argument("--offline", action="store_true", help="samo stranice iz cachea")
    ap.add_argument("--delay", type=float, default=1.0)
    a = ap.parse_args(argv)
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    recent = {(today.year, today.month)}
    recent.add((today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1))

    rows, missing = [], []
    for y, m in months((today.year, today.month)):
        f = cache / ("m_%04d-%02d.html" % (y, m))
        if not a.offline and (not f.exists() or (y, m) in recent):
            st, body = fetch(BASE + "loto7-results", {"mode": "month", "year_month": "%04d-%02d" % (y, m)})
            if st == 200 and body:
                f.write_bytes(body)
            time.sleep(a.delay)
        if not f.exists():
            missing.append("%04d-%02d" % (y, m))
            continue
        rows += parse_month(f.read_text(encoding="utf-8", errors="replace"))

    by_day = {}
    dups = []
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
    # stara igra 7/39: zadnje izvlacenje s ispravnim zapisom (brojevi do 39) i brojem vecim od 35
    def plausible(mn, bn):
        return len(mn) == 7 and len(set(mn)) == 7 and len(bn) <= 1 and all(1 <= x <= 39 for x in mn + bn)
    old_last = max((d for d in days if plausible(by_day[d][3], by_day[d][4])
                    and max(by_day[d][3] + by_day[d][4]) > 35), default=None)
    # igra 7/35 pocinje prvim ispravnim izvlacenjem 7/35 + dopunski nakon zadnjeg broja > 35
    after = [d for d in days if old_last is None or d > old_last]
    start = next((d for d in after if valid(by_day[d][3], by_day[d][4], 35)), None)
    era = [d for d in after if start is not None and d >= start]
    pre = [d for d in days if start is None or d < start]
    if not era:
        print("Nema nijednog ispravnog izvlacenja igre 7/35 s dopunskim.")
        return 2
    good, bad = [], []
    for d in era:
        _, no, game, mn, bn = by_day[d]
        (good if valid(mn, bn, 35) and game.lower().startswith("loto 7") else bad).append(d)
    dup_era = [d for d in dups if d in era]
    good = [d for d in good if d not in dup_era]

    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["datum", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "dopunski"])
        for d in good:
            w.writerow([d.isoformat()] + sorted(by_day[d][3]) + by_day[d][4])

    print("Arhiva: %d izvlacenja, %s - %s (%d mjeseci, bez stranice: %s)" % (
        len(days), days[0], days[-1], len(list(months((today.year, today.month)))),
        "%d (%s%s)" % (len(missing), ", ".join(missing[:5]), ", ..." if len(missing) > 5 else "") if missing
        else "nema"))
    if pre:
        print("Igra 7/39 (druga igra, izostavljena): %d izvlacenja, %s - %s (zadnji broj > 35: %s)" % (
            len(pre), pre[0], pre[-1], old_last))
    print("Igra 7/35 + dopunski: %d izvlacenja, %s - %s" % (len(era), era[0], era[-1]))
    for d in bad:
        _, no, game, mn, bn = by_day[d]
        print("  izbaceno %s (%d. kolo): brojevi %s, dopunski %s - neispravan zapis u izvoru" % (
            d, no, mn or "-", bn or "-"))
    for d in dup_era:
        print("  izbaceno %s: dva razlicita zapisa za isti datum" % d)
    print("Zapisano %d izvlacenja u %s" % (len(good), a.out))

    if a.payouts:
        bad_p = []
        with open(a.payouts, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["datum", "razred", "dobitnika", "isplata_eur"])
            for d in good:
                f = cache / ("w_%s.html" % d.isoformat())
                if not a.offline and not f.exists():
                    st, body = fetch(BASE + "loto7-rezultati(%s)" % d.isoformat())
                    if st == 200 and body:
                        f.write_bytes(body)
                    time.sleep(a.delay)
                pay = parse_payouts(f.read_text(encoding="utf-8", errors="replace"), d) if f.exists() else None
                if pay is None:
                    bad_p.append(d)
                    continue
                for c in CLASSES:
                    n, cents = pay[c]
                    w.writerow([d.isoformat(), c, n, "%d.%02d" % divmod(cents, 100)])
        ok_p = [d for d in good if d not in set(bad_p)]
        short = [str(d) for d in bad_p] if len(bad_p) <= 6 else (
            [str(d) for d in bad_p[:3]] + ["..."] + [str(d) for d in bad_p[-3:]])
        print("Isplate: %d izvlacenja u %s%s, bez podataka: %s" % (
            len(ok_p), a.payouts, " (%s - %s)" % (ok_p[0], ok_p[-1]) if ok_p else "",
            "%d (%s)" % (len(bad_p), ", ".join(short)) if bad_p else "nema"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
