#!/usr/bin/env python3
"""FAZA 3 — početni skup od N redaka (sve nasumično preko modula secrets).

Glavni brojevi: N×5 mjesta na 50 brojeva, svaki broj 4 ili 5 puta (za N=44: 20 brojeva 5×, 30 brojeva 4×);
bilo koja dva retka dijele najviše 1 glavni broj.
Euro brojevi: N×2 mjesta na 12 brojeva, svaki 7 ili 8 puta (za N=44: 8 brojeva 7×, 4 broja 8×);
svaki Euro par u skupu je različit. Pridruživanje Euro parova glavnim retcima je nasumično.

Uporaba:  python3 init_set.py IZLAZ.txt            (jedan skup)
          python3 init_set.py --count 20 --outdir sets/init --prefix A   (više skupova)
"""
from __future__ import annotations

import argparse
import os
import secrets
import sys

import ej44common as C

RNG = secrets.SystemRandom()


def _usage_profile(n_slots: int, n_numbers: int):
    base, extra = divmod(n_slots, n_numbers)
    nums = list(range(1, n_numbers + 1))
    RNG.shuffle(nums)
    high = set(nums[:extra])
    return {x: base + (1 if x in high else 0) for x in range(1, n_numbers + 1)}


def _initial_rows(profile: dict, n_rows: int, k: int):
    """Nasumično rasporedi mjesta u retke tako da u retku nema ponovljenih brojeva."""
    while True:
        slots = [x for x, c in profile.items() for _ in range(c)]
        RNG.shuffle(slots)
        rows = [[] for _ in range(n_rows)]
        ok = True
        for x in slots:
            cand = [r for r in range(n_rows) if len(rows[r]) < k and x not in rows[r]]
            if not cand:
                ok = False
                break
            rows[RNG.choice(cand)].append(x)
        if ok:
            return rows


def _pairs(row):
    s = sorted(row)
    return [(s[i], s[j]) for i in range(len(s)) for j in range(i + 1, len(s))]


def _local_search(rows, forbidden_sets=frozenset(), max_iter=2_000_000):
    """Zamjene brojeva među retcima (čuva korištenje) dok nijedan par brojeva nije u 2+ retka
    i nijedan redak nije zabranjen (glavni 5-set odigranog retka)."""
    pc = {}
    for r in rows:
        for p in _pairs(r):
            pc[p] = pc.get(p, 0) + 1

    def excess():
        return sum(v - 1 for v in pc.values() if v > 1) + 10 * sum(1 for r in rows if frozenset(r) in forbidden_sets)

    cost = excess()
    n = len(rows)
    it = 0
    while cost > 0 and it < max_iter:
        it += 1
        r, s = RNG.randrange(n), RNG.randrange(n)
        if r == s:
            continue
        i, j = RNG.randrange(len(rows[r])), RNG.randrange(len(rows[s]))
        a, b = rows[r][i], rows[s][j]
        if a == b or b in rows[r] or a in rows[s]:
            continue
        old_r, old_s = list(rows[r]), list(rows[s])
        new_r = list(old_r); new_r[i] = b
        new_s = list(old_s); new_s[j] = a
        changes = {}
        for p in _pairs(old_r) + _pairs(old_s):
            changes[p] = changes.get(p, 0) - 1
        for p in _pairs(new_r) + _pairs(new_s):
            changes[p] = changes.get(p, 0) + 1
        d = 0
        for p, ch in changes.items():
            if ch:
                v = pc.get(p, 0)
                d += max(0, v + ch - 1) - max(0, v - 1)
        d += 10 * ((frozenset(new_r) in forbidden_sets) + (frozenset(new_s) in forbidden_sets)
                   - (frozenset(old_r) in forbidden_sets) - (frozenset(old_s) in forbidden_sets))
        if d <= 0:
            rows[r], rows[s] = new_r, new_s
            for p, ch in changes.items():
                if ch:
                    pc[p] = pc.get(p, 0) + ch
            cost += d
    return cost == 0


def make_init_set(n: int = 44, played=()):
    played = [C.normalize_row(r) for r in played]
    forbidden = frozenset(frozenset(m) for m, _ in played)
    while True:
        prof_m = _usage_profile(n * 5, 50)
        main_rows = _initial_rows(prof_m, n, 5)
        if not _local_search(main_rows, forbidden):
            continue
        prof_e = _usage_profile(n * 2, 12)
        euro_rows = _initial_rows(prof_e, n, 2)
        if not _local_search(euro_rows):          # par u 2+ retka = ponovljeni Euro par
            continue
        RNG.shuffle(euro_rows)                    # nasumično pridruživanje
        rows = [(tuple(sorted(m)), tuple(sorted(e))) for m, e in zip(main_rows, euro_rows)]
        if not C.validate_rows(rows, played, n) and check_init_constraints(rows):
            return rows


def check_init_constraints(rows) -> bool:
    n = len(rows)
    um, ue = C.usage(rows)
    bm, xm = divmod(n * 5, 50)
    be, xe = divmod(n * 2, 12)
    ok_m = sorted(um.values()) == [bm] * (50 - xm) + [bm + 1] * xm
    ok_e = sorted(ue.values()) == [be] * (12 - xe) + [be + 1] * xe
    d = C.dispersion(rows)
    return ok_m and ok_e and d["max_main_overlap"] <= 1 and d["repeated_euro_pairs"] == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", help="izlazna datoteka (jedan skup)")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--prefix", default="init")
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = C.load_config()
    n = args.n or cfg["N"]
    played = C.load_played()
    paths = []
    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        paths = [os.path.join(args.outdir, f"{args.prefix}_{k:03d}.txt") for k in range(args.count)]
    elif args.out:
        paths = [args.out]
    else:
        ap.error("navedi IZLAZ ili --outdir")
    for p in paths:
        rows = make_init_set(n, played)
        C.write_rows(p, rows, header="FAZA 3 početni skup (secrets): korištenje 4/5 i 7/8, pakiranje, različiti Euro parovi")
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
