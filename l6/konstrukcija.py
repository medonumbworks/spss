#!/usr/bin/env python3
"""konstrukcija.py - pocetni skupovi za l6.py iz teorije preklapanja: Loto 6, N = 16 jednostavnih kombinacija.

Pokretanje:  python3 konstrukcija.py --dir D   (zapisuje D/kandidati.txt; N u D/config.py mora biti 16)
Zatim:       python3 l6.py --dir D             (skupovi se dorade i natjecu ravnopravno s 20 pokretanja SA)
Izlazni kodovi: 0 zapisano; 2 config.py nema N = 16.

Zasto bas ova struktura (sve brojke tocno provjerava tests.py, test_konstrukcija):
- P(5+) i P(4+) su na gornjoj granici N * p tocno kada svaki par kombinacija dijeli najvise 1 broj
  (cinjenica 4). Ostaje P(bilo koji dobitak) = P(3+ u nekoj kombinaciji).
- Ukljucivanje-iskljucivanje: |unija| = sum |A_i| - sum_parovi |A_i n A_j| + sum_trojke |A_i n A_j n A_k| - ...
  |A_i| = 194.130 glavnih izvlacenja; par bez zajednickog broja dijeli 400 izvlacenja s 3+ u obje, par s jednim
  zajednickim brojem 3.700 (sustav.c pairs 6).
- 16 x 6 = 96 mjesta na 45 brojeva: broj parova sa zajednickim brojem je sum C(r_x, 2) po brojevima (r_x =
  koliko kombinacija sadrzi x); najmanji je 57, uz 39 brojeva po 2 puta i 6 brojeva po 3 puta.
- Trojka kombinacija koje se u parovima sijeku u tri razlicita broja ("pravi trokut") ima 64 izvlacenja s 3+ u
  sve tri; trojka kroz isti broj i trojka s manje od tri presjeka imaju 0. Uz 57 parova bolje je sto vise pravih
  trokuta; za zadanu raspodjelu najvise ih ima struktura u kojoj su susjedi svake kombinacije svi medusobno
  povezani, a uz 6 trostrukih brojeva jedina takva struktura je unija dva potpuna grafa parova:
    K7: 7 kombinacija, svaki od 21 para dijeli svoj broj (21 broj po 2 puta),
    K9: 9 kombinacija = bridovi 3-regularnog grafa na 6 vrhova (K3,3 ili prizma); svaki vrh je broj u 3
        kombinacije (6 brojeva po 3 puta), a svaki par bridova bez zajednickog vrha dijeli svoj broj (18 brojeva).
  Svih 45 brojeva iskoristeno je tocno; pravih trokuta je 35 + 78 = 113.
- To nije dokaz globalnog optimuma: l6.py oba skupa doraduje, provjerava tocnim prebrojavanjem i usporeduje s
  pokretanjima SA; bira se samo po tocnim vjerojatnostima. Imena brojeva su nebitna (l6.py ih za BEZ_SUSJEDNIH
  preimenuje); ovdje su dodijeljena redom.
"""
import argparse
import itertools
import sys
from pathlib import Path

import l6lib as L

N16 = 16
K33 = [(a, b) for a in range(3) for b in range(3, 6)]
PRIZMA = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)]
VARIJANTE = (("K7 + K9 (K3,3)", K33), ("K7 + K9 (prizma)", PRIZMA))


def k7_k9(cubic_edges):
    """16 kombinacija (liste brojeva): K7 na brojevima 1..21, K9 iz 3-regularnog grafa na 6 vrhova (9 bridova)."""
    num = iter(range(1, L.NN + 1))
    blocks = [[] for _ in range(N16)]
    for a, b in itertools.combinations(range(7), 2):
        x = next(num)
        blocks[a].append(x)
        blocks[b].append(x)
    for v in range(6):
        x = next(num)
        for k, e in enumerate(cubic_edges):
            if v in e:
                blocks[7 + k].append(x)
    for k, l in itertools.combinations(range(9), 2):
        if not set(cubic_edges[k]) & set(cubic_edges[l]):
            x = next(num)
            blocks[7 + k].append(x)
            blocks[7 + l].append(x)
    if next(num, None) is not None or any(len(b) != L.KK for b in blocks):
        raise AssertionError("konstrukcija: ocekivano 16 kombinacija po 6 brojeva i svih 45 brojeva")
    return [sorted(b) for b in blocks]


def candidates_text():
    out = ["# kandidati.txt - pocetni skupovi za l6.py iz konstrukcija.py (teorija: vidi konstrukcija.py)",
           "# skupovi su odvojeni praznim retkom; l6.py ih doraduje i usporeduje s pokretanjima SA", ""]
    for name, edges in VARIJANTE:
        out.append("# %s" % name)
        out += [" ".join(str(x) for x in c) for c in k7_k9(edges)]
        out.append("")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="kandidati.txt (K7 + K9) za l6.py, N = 16")
    ap.add_argument("--dir", default=str(L.PROJECT_DIR))
    d = Path(ap.parse_args(argv).dir).resolve()
    try:
        cfg, missing = L.load_config(d / "config.py")
    except L.InputError as e:
        print("NIJE ZAPISANO: greska u config.py: %s" % e)
        return 2
    if cfg is None or "N" in missing or cfg["N"] != N16:
        print("NIJE ZAPISANO: konstrukcija postoji samo za N = %d (config.py: N = %s)."
              % (N16, None if cfg is None or "N" in missing else cfg["N"]))
        return 2
    (d / L.CANDIDATES_FILE).write_text(candidates_text(), encoding="utf-8")
    print("Zapisano: %s (%d skupa po %d kombinacija)" % (d / L.CANDIDATES_FILE, len(VARIJANTE), N16))
    return 0


if __name__ == "__main__":
    sys.exit(main())
