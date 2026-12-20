#!/usr/bin/env python3
"""sustav.py - Loto 6: N punih sustava od K brojeva (i Joker brojevi) za najvece vjerojatnosti dobitka.

Pokretanje:  python3 sustav.py --dir D        (ulazi u D: config.py, played.txt, prizes.csv, history.csv)
Puni sustav od K brojeva = svih C(K,6) kombinacija tih brojeva (K = 7: 7 kombinacija).  Sve vjerojatnosti
racuna C evaluator (l6eval.c) tocno, preko svih 317.657.340 ishoda, na razvijenim kombinacijama.
Pretraga (sustav.c): 20 pokretanja sa seedovima iz secrets; u svakom kaljenje na tocnim parnim
preklapanjima pokrivenosti i lokalna pretraga s tocnim brojacima svih 8.145.060 izvlacenja;
leksikografski 5+ -> 4+ -> bilo koji dobitak; jednako dobre (< 0,0001 postotnog boda) bira secrets.
Joker: na svakom od 6 mjesta svaka znamenka najvise jednom (najbolje i za pogadanje zdesna i slijeva).
Izlaz u D: kombinacije.xlsx (listovi "sustavi", "kombinacije", "joker"; bez formula) i report.md.
Izlazni kodovi: 0 gotovo; 2 treba upisati ili ispraviti ulaz; 3 budzet premasen; 4 C program se ne moze
pokrenuti; 5 test ili provjera nije prosla.
"""
import argparse
import itertools
import secrets
import subprocess
import sys
import time
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from math import comb
from pathlib import Path

import l6
import l6lib as L

K_MIN, K_MAX = 7, 12
N_SYS_MAX = 250                       # sustav.c: NMAX
JOKER_MAX = 10
JD = 6                                # znamenki Joker broja
STEPS_MAX = 200_000_000
STEPS_PER_SYS = 4_000_000
SA_T0, SA_T1, SA_W5 = 600.0, 5.0, 1e6
RAND_SETS = 20
SIMPLE = {"any": 194_130 * L.NBON, "p4": 11_350 * L.NBON, "p5": 235 * L.NBON, "p51": 273, "p6": L.NBON}

TEMPLATE = '''# config.py - ulaz za sustav.py (Loto 6, puni sustavi, izvlacenje {draw})
# Upisite vrijednosti umjesto None, spremite i ponovno pokrenite:  python3 sustav.py --dir <ovaj direktorij>
N = None               # broj punih sustava (cijeli broj >= 1)
K = 7                  # brojeva u sustavu: puni sustav od K brojeva = C(K,6) kombinacija (K = 7 -> 7)
CIJENA = None          # cijena jedne kombinacije u EUR (prema uplatnom mjestu / lutrija.hr)
BUDZET_EUR = None      # najvise EUR: N * C(K,6) * CIJENA (+ JOKER_N * CIJENA_JOKER) <= BUDZET_EUR
JOKER_N = 0            # broj Joker brojeva (0 .. 10)
CIJENA_JOKER = None    # cijena jednog Jokera u EUR; None = nepoznata (ulog za Joker tada nije u provjeri)
PRAG_VELIKI = 10000    # prag velikog dobitka u EUR (samo uz iznose u prizes.csv)
BEZ_SUSJEDNIH = False  # True: nijedan sustav nema dva uzastopna broja
MAX_ZAJEDNICKIH = 5    # najvise zajednickih brojeva dvaju sustava (0..5; 5 = ne ogranicava)
'''.format(draw=L.DRAW_LABEL)


def say(*a):
    print(*a, flush=True)


def pl(n, one, few, many):
    """Hrvatski oblik uz broj: 1, 21 ... -> one; 2-4, 22-24 ... -> few; ostalo -> many."""
    if n % 10 == 1 and n % 100 != 11:
        return one
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


# ----------------------------------------------------------------------------- ulaz
def _int(name, v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise L.InputError("%s mora biti cijeli broj %d..%d (sada: %r)" % (name, lo, hi, v))
    return v


def load_cfg(path):
    """Vraca (cfg, nedostaje); cfg je None ako config.py ne postoji."""
    if not path.exists():
        return None, ["N", "CIJENA", "BUDZET_EUR"]
    vals = L._parse_config_text(path.read_text(encoding="utf-8"))
    missing = [k for k in ("N", "CIJENA", "BUDZET_EUR") if vals.get(k, None) is None or vals[k] is L._UNFILLED]
    if missing:
        return vals, missing
    for k, v in vals.items():
        if v is L._UNFILLED:
            raise L.InputError("%s nije upisan" % k)
    cfg = {"K": _int("K", vals.get("K", 7), K_MIN, K_MAX)}
    ncomb = comb(cfg["K"], L.KK)
    cfg["N"] = _int("N", vals["N"], 1, min(N_SYS_MAX, L.N_MAX // ncomb))
    cfg["CIJENA"] = L._number("CIJENA", vals["CIJENA"], 0, True)
    cfg["BUDZET_EUR"] = L._number("BUDZET_EUR", vals["BUDZET_EUR"], 0, False)
    cfg["JOKER_N"] = _int("JOKER_N", vals.get("JOKER_N", 0), 0, JOKER_MAX)
    cj = vals.get("CIJENA_JOKER", None)
    cfg["CIJENA_JOKER"] = None if cj is None else L._number("CIJENA_JOKER", cj, 0, True)
    cfg["PRAG_VELIKI"] = L._number("PRAG_VELIKI", vals.get("PRAG_VELIKI", 10000), 0, True)
    cfg["BEZ_SUSJEDNIH"] = vals.get("BEZ_SUSJEDNIH", False)
    if not isinstance(cfg["BEZ_SUSJEDNIH"], bool):
        raise L.InputError("BEZ_SUSJEDNIH mora biti True ili False (sada: %r)" % (cfg["BEZ_SUSJEDNIH"],))
    cfg["MAX_ZAJEDNICKIH"] = _int("MAX_ZAJEDNICKIH", vals.get("MAX_ZAJEDNICKIH", 5), 0, L.KK - 1)
    return cfg, []


# ----------------------------------------------------------------------------- sustavi
def expand(s):
    return [L.to_mask(c) for c in itertools.combinations(L.from_mask(s), L.KK)]


def single_sys(K):
    """Tocni brojevi za jedan puni sustav od K brojeva: izvlacenja (any/p4/p5 x 39) i ishodi (p51, p6)."""
    ge = {k: sum(comb(K, j) * comb(L.NN - K, L.KK - j) for j in range(k, L.KK + 1)) for k in (3, 4, 5)}
    return {"any": ge[3] * L.NBON, "p4": ge[4] * L.NBON, "p5": ge[5] * L.NBON,
            "p51": comb(K, 6) * L.NBON + comb(K, 5) * (L.NN - K) * (K - 5), "p6": comb(K, 6) * L.NBON}


def run_c(binary, mode, text):
    p = subprocess.run([str(binary), mode], input=text, capture_output=True, text=True)
    if p.returncode != 0:
        raise L.EvalError("sustav %s nije uspio (kod %d): %s" % (mode, p.returncode, p.stderr.strip()))
    return p.stdout


def c_count(sbin, systems, K):
    f = run_c(sbin, "count", "%d %d %s\n" % (len(systems), K, " ".join(str(s) for s in systems))).split()
    return {"p5": int(f[1]) * L.NBON, "p4": int(f[2]) * L.NBON, "any": int(f[3]) * L.NBON}


def c_pairs(sbin, K):
    out = {}
    for ln in run_c(sbin, "pairs", "%d\n" % K).splitlines():
        f = ln.split()
        out[int(f[1])] = (int(f[2]), int(f[3]), int(f[4]))
    return out


def c_search(sbin, n, K, nosusj, maxc, seeds, steps):
    head = "%d %d %d %d %d %d %r %r %r" % (n, K, len(seeds), steps, 1 if nosusj else 0, maxc, SA_T0, SA_T1, SA_W5)
    text = head + "\n" + "\n".join(" ".join(str(x) for x in s) for s in seeds) + "\n"
    out, runs = run_c(sbin, "sa", text).splitlines(), []
    for a, b in zip(out[0::2], out[1::2]):
        f, g = a.split(), b.split()
        if f[0] != "RUN" or g[0] != "SYS":
            raise L.EvalError("sustav sa: neocekivan izlaz")
        runs.append({"r": int(f[1]), "V5": int(f[2]), "V4": int(f[3]), "V3": int(f[4]), "E1": int(f[5]),
                     "moves": int(f[6]), "acc": int(f[7]), "secs": float(f[8]), "ok": f[9] == "1",
                     "sys": [int(x) for x in g[1:]]})
    if len(runs) != len(seeds):
        raise L.EvalError("sustav sa: %d od %d pokretanja" % (len(runs), len(seeds)))
    return runs


def random_systems(n, K, nosusj, maxc, rng):
    for _ in range(1000):
        out = []
        for _ in range(200_000):
            if len(out) == n:
                return out
            s = L.to_mask(rng.sample(range(1, L.NN + 1), K))
            if nosusj and L.has_consecutive(s):
                continue
            if all(L.popcount(s & t) <= maxc for t in out):
                out.append(s)
    raise L.InputError("nije pronaden slucajan skup %d sustava uz zadana pravila" % n)


def max_common_sys(systems):
    return [max((L.popcount(a & b) for j, b in enumerate(systems) if j != i), default=0)
            for i, a in enumerate(systems)]


# ----------------------------------------------------------------------------- Joker
def joker_set(n, rng):
    perms = []
    for _ in range(JD):
        p = list(range(10))
        rng.shuffle(p)
        perms.append(p)
    return ["".join(str(perms[q][j]) for q in range(JD)) for j in range(n)]


def joker_formula(nums):
    """Broj od 10^6 Joker brojeva u kojima barem jedan od nums pogada >= k zadnjih (desno) / prvih (lijevo)
    znamenki, k = 1..6: (broj razlicitih k-zavrsetaka / k-pocetaka) * 10^(6-k)."""
    r = [len({x[JD - k:] for x in nums}) * 10 ** (JD - k) for k in range(1, JD + 1)]
    l_ = [len({x[:k] for x in nums}) * 10 ** (JD - k) for k in range(1, JD + 1)]
    return {"desno": r, "lijevo": l_}


def joker_enum(nums):
    """Isto kao joker_formula, ali nabrajanjem svih 10^6 izvucenih Joker brojeva (numpy)."""
    import numpy as np
    allw = np.arange(10 ** JD, dtype=np.int64)
    W = np.stack([(allw // 10 ** (JD - 1 - q)) % 10 for q in range(JD)], axis=1).astype(np.int8)
    best_r = np.zeros(10 ** JD, dtype=np.int8)
    best_l = np.zeros(10 ** JD, dtype=np.int8)
    for x in nums:
        eq = W == np.array([int(c) for c in x], dtype=np.int8)
        best_l = np.maximum(best_l, np.cumprod(eq, axis=1).sum(axis=1).astype(np.int8))
        best_r = np.maximum(best_r, np.cumprod(eq[:, ::-1], axis=1).sum(axis=1).astype(np.int8))
    return {"desno": [int(np.count_nonzero(best_r >= k)) for k in range(1, JD + 1)],
            "lijevo": [int(np.count_nonzero(best_l >= k)) for k in range(1, JD + 1)]}


# ----------------------------------------------------------------------------- testovi sustava
def phase_sustav(binary, sbin, K, rng):
    """Jedan sustav i parna preklapanja: sustav.c (brojaci i formula) = l6eval na razvijenim kombinacijama."""
    lines, ok = [], True
    s1 = L.to_mask(rng.sample(range(1, L.NN + 1), K))
    exp = single_sys(K)
    got = L.eval_sets(binary, [expand(s1)], detail=False)[0]
    cnt = c_count(sbin, [s1], K)
    good = all(got[k] == exp[k] for k in exp) and all(cnt[k] == exp[k] for k in cnt)
    ok &= good
    lines.append("  jedan sustav (%s): 5+ %s, 4+ %s, 3+ %s izvlacenja; 5+1 ili bolje %s ishoda; 6: %d kombinacija "
                 "- formula = l6eval = sustav.c: %s" % (L.fmt_combo(s1), L.fmt_int(exp["p5"] // L.NBON),
                                                        L.fmt_int(exp["p4"] // L.NBON), L.fmt_int(exp["any"] // L.NBON),
                                                        L.fmt_int(exp["p51"]), comb(K, 6), "OK" if good else "NE"))
    pairs = c_pairs(sbin, K)
    sets, outside = [], [x for x in range(1, L.NN + 1) if x not in L.from_mask(s1)]
    ins = L.from_mask(s1)
    for m in range(K + 1):
        s2 = L.to_mask(rng.sample(ins, m) + rng.sample(outside, K - m))
        sets.append((m, s2))
    ev = L.eval_sets(binary, [expand(s1) + expand(s2) for _, s2 in sets], detail=False)
    good = True
    for (m, s2), e in zip(sets, ev):
        o = tuple((2 * exp[k] - e[k]) // L.NBON for k in ("p5", "p4", "any"))
        good &= o == pairs[m] and c_count(sbin, [s1, s2], K) == {k: e[k] for k in ("p5", "p4", "any")}
    ok &= good
    lines.append("  dva sustava s m = 0..%d zajednickih: preklapanja 5+/4+/3+ (formula) = l6eval = brojaci: %s; "
                 "npr. m = 2: %s, m = 3: %s izvlacenja s 4+ u oba" % (K, "OK" if good else "NE",
                                                                      L.fmt_int(pairs[2][1]), L.fmt_int(pairs[3][1])))
    return ok, lines, pairs


# ----------------------------------------------------------------------------- izvjestaj
def pct(c, total=L.NOUT):
    return L.fmt_pct(Fraction(c, total))


def build_report(x):
    cfg, n, K, M = x["cfg"], x["n"], x["K"], x["M"]
    jn = cfg["JOKER_N"]
    rules = "bez susjednih %s, max zajedničkih između sustava %s" % (
        "uključeno" if cfg["BEZ_SUSJEDNIH"] else "isključeno",
        "ne ograničava (5)" if cfg["MAX_ZAJEDNICKIH"] >= 5 else str(cfg["MAX_ZAJEDNICKIH"]))
    if not jn:
        jtxt = "bez Jokera"
    elif cfg["CIJENA_JOKER"] is None:
        jtxt = "Joker: %d × cijena nije upisana (ulog za Joker nije u provjeri budžeta)" % jn
    else:
        jtxt = "Joker: %d × %s = %s" % (jn, L.fmt_eur(cfg["CIJENA_JOKER"]), L.fmt_eur(x["joker_stake"]))
    sus = lambda c: pl(c, "sustav", "sustava", "sustava")
    out = ["# Loto 6 – %d %s %s od %d brojeva (%d %s)%s, izvlačenje %s"
           % (n, pl(n, "puni", "puna", "punih"), sus(n), K, M, l6.plural_komb(M),
              " + %d %s" % (jn, pl(jn, "Joker broj", "Joker broja", "Joker brojeva")) if jn else "",
              L.DRAW_LABEL.replace("nedjelja", "u nedjelju")),
           "",
           "Generirano %s · ulog %s = %d × %d × %s (cijena iz config.py, provjerite je na uplatnom mjestu) · %s · "
           "budžet %s · već uplaćeno: ništa · pravila: %s." % (
               x["when"], L.fmt_eur(x["stake"]), n, comb(K, 6), L.fmt_eur(cfg["CIJENA"]), jtxt,
               L.fmt_eur(cfg["BUDZET_EUR"]), rules),
           "",
           "| Kriterij (točno, svih 317.657.340 ishoda) | %d %s (izabrano) | %d %s %s (prosjek %d) | "
           "granica %d %s | %d %s %s (prosjek %d) | granica %d %s |"
           % (n, sus(n), n, pl(n, "slučajni", "slučajna", "slučajnih"), sus(n), RAND_SETS, n, sus(n), M,
              pl(M, "slučajna zasebna", "slučajne zasebne", "slučajnih zasebnih"), l6.plural_komb(M), RAND_SETS, M,
              l6.plural_komb(M)),
           "|---|---:|---:|---:|---:|---:|"]
    for k, name in l6.CRIT:
        f = L.fmt_odds if k == "p6" else pct
        out.append("| %s | %s | %s | %s | %s | %s |" % (name, f(x["st"][k]), f(x["rs_avg"][k]), f(x["b_sys"][k]),
                                                       f(x["rc_avg"][k]), f(x["b_simple"][k])))
    p4 = [Fraction(r["V4"], L.NDRAWS) for r in x["runs"]]
    out += ["",
            "Pretraga: %d pokretanja (seedovi iz secrets); u svakom kaljenje %s koraka na točnim parnim preklapanjima "
            "pokrivenosti, zatim lokalna pretraga s točnim brojačima svih 8.145.060 izvlačenja; leksikografski 5+ → 4+ → "
            "bilo koji. P(4+) u %d pokretanja: %s – %s; jednako dobrih na vrhu: %d (bira secrets)."
            % (len(x["runs"]), L.fmt_int(x["steps"]), len(x["runs"]), L.fmt_pct(min(p4)), L.fmt_pct(max(p4)),
               x["ties"]),
            "Provjere: brojači pretrage = C evaluator za svih %d; jedan sustav i parna preklapanja (m = 0..%d) = C "
            "evaluator; svih %d %s različito; lokalni optimum (nijedna zamjena jednog broja ne poboljšava)."
            % (len(x["runs"]), K, M, l6.plural_komb(M)),
            "",
            "Napomene:",
            "- U punom sustavu od %d brojeva svake dvije kombinacije dijele %d brojeva, pa %d %s %s manje "
            "izvlačenja od %d %s %s istog uloga (zadnja dva stupca). Očekivani povrat po euru isti je za svaki "
            "izbor; sustav samo grupira dobitke (npr. 6 pogodaka u sustavu od 7 = jedna šestica i šest petica)."
            % (K, L.KK - 1, n, sus(n), "pokriva" if n % 10 == 1 and n % 100 != 11 else "pokrivaju", M,
               pl(M, "zasebne", "zasebnih", "zasebnih"), pl(M, "kombinacije", "kombinacija", "kombinacija"))]
    if x["maxc_sys"] <= 3:
        mc = x["maxc_sys"]
        out.append("- Između sustava najviše %d %s, pa su P(5+) i P(5+1 ili bolje) na gornjoj granici; "
                   "max_zajednickih u listu „kombinacije” je 5 jer to vrijedi unutar svakog sustava."
                   % (mc, pl(mc, "zajednički broj", "zajednička broja", "zajedničkih brojeva")))
    if not cfg["BEZ_SUSJEDNIH"] and cfg["MAX_ZAJEDNICKIH"] >= 5:
        out.append("- Pravila koja ne podižu nijednu vjerojatnost nisu uključena; „najbolje prakse” ovdje su točan "
                   "izračun i pretraga, ne izbor „sretnih” ili „nepopularnih” brojeva (svi 1–45 ravnopravni).")
    if x["bt"]:
        bt, nd = x["bt"], x["bt_n"]
        out.append("- Backtest (samo informativno, %d izvlačenja %s – %s): bilo koji dobitak %d (očekivano %s), 4+ %d (%s), "
                   "5+ %d (%s). Prošla izvlačenja ne utječu na buduća." % (
                       nd, x["bt_from"], x["bt_to"], bt["any"], L._fmt_dec(Fraction(x["st"]["any"] * nd, L.NOUT), 1),
                       bt["p4"], L._fmt_dec(Fraction(x["st"]["p4"] * nd, L.NOUT), 1), bt["p5"],
                       L._fmt_dec(Fraction(x["st"]["p5"] * nd, L.NOUT), 1)))
    if jn:
        jf, ja = x["joker"], x["joker_rand"]
        out += ["",
                "## Joker (%d %s): P(barem jedan pogađa k znamenki zaredom)" % (jn, pl(jn, "broj", "broja", "brojeva")),
                "",
                "| k | zdesna (zadnjih k) | slijeva (prvih k) | %d %s, zdesna (prosjek %d) | granica |"
                % (jn, pl(jn, "slučajni", "slučajna", "slučajnih"), RAND_SETS),
                "|---|---:|---:|---:|---:|"]
        for k in range(1, JD + 1):
            out.append("| %d | %s | %s | %s | %s |" % (k, pct(jf["desno"][k - 1], 10 ** JD), pct(jf["lijevo"][k - 1], 10 ** JD),
                                                     pct(ja[k - 1], 10 ** JD), pct(min(10 ** JD, jn * 10 ** (JD - k)), 10 ** JD)))
        out += ["",
                "Pravila Jokera (s koje strane se pogađa, koji razredi donose dobitak i koliko, cijena, može li se broj "
                "birati) nisu provjerena: službene stranice nisu bile dostupne. Na svakom od 6 mjesta svaka je znamenka "
                "najviše jednom, pa je vjerojatnost za svaki k najveća moguća i zdesna i slijeva. Ako Joker broj dodjeljuje "
                "uplatni terminal, ovi brojevi se ne mogu upisati."]
    out += ["", "## Sustavi (isti popis: kombinacije.xlsx, list „sustavi”)", ""]
    sy = x["systems"]
    for a in range(0, len(sy), 3):
        out.append(" · ".join("%d) %s" % (i + 1, L.fmt_combo(sy[i])) for i in range(a, min(a + 3, len(sy)))) + "  ")
    if jn:
        out += ["", "Joker: " + ", ".join(x["jokers"])]
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- tok
def run(d):
    t_start = time.time()
    cfgp = d / "config.py"
    try:
        cfg, missing = load_cfg(cfgp)
    except L.InputError as e:
        raise l6.Stop(2, "NIJE IZRACUNATO: config.py: %s." % e)
    if cfg is None:
        d.mkdir(parents=True, exist_ok=True)
        cfgp.write_text(TEMPLATE, encoding="utf-8")
        raise l6.Stop(2, "NIJE IZRACUNATO: %s nije postojao; zapisan je predlozak. Upisite N, CIJENA i BUDZET_EUR "
                         "i ponovno pokrenite." % cfgp)
    if missing:
        raise l6.Stop(2, "NIJE IZRACUNATO: u %s nisu upisani: %s." % (cfgp, ", ".join(missing)))
    n, K = cfg["N"], cfg["K"]
    M = n * comb(K, 6)
    stake = Decimal(M) * cfg["CIJENA"]
    jstake = None
    if cfg["JOKER_N"] and cfg["CIJENA_JOKER"] is not None:
        jstake = Decimal(cfg["JOKER_N"]) * cfg["CIJENA_JOKER"]
    total = stake + (jstake or 0)
    if total > cfg["BUDZET_EUR"]:
        raise l6.Stop(3, "NIJE IZRACUNATO: budzet premasen: %d × %d × %s%s = %s > BUDZET_EUR = %s. Smanjite N ili "
                         "povecajte budzet." % (n, comb(K, 6), L.fmt_eur(cfg["CIJENA"]),
                                                " + Joker %s" % L.fmt_eur(jstake) if jstake else "", L.fmt_eur(total),
                                                L.fmt_eur(cfg["BUDZET_EUR"])))
    say("Budzet: %s%s <= %s: OK%s" % (L.fmt_eur(stake), " + Joker %s" % L.fmt_eur(jstake) if jstake else "",
                                       L.fmt_eur(cfg["BUDZET_EUR"]),
                                       "; cijena Jokera nije upisana (ulog za Joker nije u provjeri)"
                                       if cfg["JOKER_N"] and jstake is None else ""))
    pl = d / "played.txt"
    if pl.exists():
        try:
            played = L.load_played(pl)
        except L.InputError as e:
            raise l6.Stop(2, "NIJE IZRACUNATO: played.txt: %s." % e)
        if played:
            raise l6.Stop(2, "NIJE IZRACUNATO: played.txt ima %d kombinacija; sustav.py racuna samo kad nista nije "
                             "uplaceno." % len(played))
    amounts, prize_note = None, "prizes.csv ne postoji"
    pz = d / "prizes.csv"
    if pz.exists():
        try:
            amounts, msgs = L.load_prizes(pz)
            prize_note = msgs[0] if msgs else ""
        except L.InputError as e:
            raise l6.Stop(2, "NIJE IZRACUNATO: prizes.csv: %s." % e)
    if cfg["JOKER_N"]:
        try:
            import numpy  # noqa: F401
        except ImportError:
            raise l6.Stop(4, "NIJE IZRACUNATO: provjera Jokera treba numpy (pip install numpy).")

    # faza 1: C programi i testovi
    try:
        binary = L.ensure_binary()
        sbin = L.ensure_binary(name="sustav")
    except L.EvalError as e:
        raise l6.Stop(4, "NIJE IZRACUNATO: C program se ne moze prevesti ili pokrenuti (%s). Nijedan skup nije "
                         "optimiziran." % e)
    rng = secrets.SystemRandom()
    say("Faza 1: testovi evaluatora i sustava")
    ok1, lines1, _, _ = l6.phase1(binary)
    ok2, lines2, pairs = phase_sustav(binary, sbin, K, rng)
    for ln in lines1 + lines2:
        say(ln)
    if not (ok1 and ok2):
        raise l6.Stop(5, "NIJE IZRACUNATO: test evaluatora ili sustava nije prosao. Nijedan skup nije optimiziran.")

    # faza 2: pretraga
    steps = min(STEPS_MAX, STEPS_PER_SYS * n)
    nosusj, maxc = cfg["BEZ_SUSJEDNIH"], cfg["MAX_ZAJEDNICKIH"]
    say("Faza 2: %d pokretanja pretrage (%d sustava od %d, %s koraka kaljenja)..." % (L.SA_RUNS, n, K, L.fmt_int(steps)))
    t0 = time.time()
    runs = c_search(sbin, n, K, nosusj, maxc, [L.new_seed() for _ in range(L.SA_RUNS)], steps)
    say("  gotovo za %.0f s" % (time.time() - t0))
    if not all(r["ok"] for r in runs):
        raise l6.Stop(5, "GRESKA: pretraga sustava nije prosla vlastitu provjeru (brojaci ili pravila).")
    stake_c, prag_c = L.euro_cents(stake), L.euro_cents(cfg["PRAG_VELIKI"])
    ev = L.eval_sets(binary, [[t for s in r["sys"] for t in expand(s)] for r in runs], amounts, stake_c, prag_c,
                     detail=False)
    for r, e in zip(runs, ev):
        combos = [t for s in r["sys"] for t in expand(s)]
        if (e["p5"], e["p4"], e["any"]) != tuple(L.NBON * r[k] for k in ("V5", "V4", "V3")):
            raise l6.Stop(5, "GRESKA: brojaci pretrage i C evaluator se ne slazu (pokretanje %d)." % r["r"])
        if len(set(combos)) != M or e["p6"] != L.NBON * M or len(set(r["sys"])) != n:
            raise l6.Stop(5, "GRESKA: ponovljena kombinacija ili sustav (pokretanje %d)." % r["r"])
    (st, best, systems), ties = L.lexi_select([(e, r, r["sys"]) for e, r in zip(ev, runs)])
    systems = sorted(systems, key=lambda s: L.from_mask(s))
    combos = [t for s in systems for t in expand(s)]
    if L.eval_sets(binary, [combos], amounts, stake_c, prag_c, detail=False)[0]["p4"] != st["p4"]:
        raise l6.Stop(5, "GRESKA: ponovna evaluacija izabranog skupa ne odgovara.")
    mcs = max_common_sys(systems)
    if nosusj and any(L.has_consecutive(s) for s in systems) or max(mcs) > maxc:
        raise l6.Stop(5, "GRESKA: izabrani sustavi krse pravila.")

    # usporedbe
    b_sys = {k: min(L.NOUT, n * v) for k, v in single_sys(K).items()}
    b_simple = {k: min(L.NOUT, M * v) for k, v in SIMPLE.items()}
    if any(st[k] > b_sys[k] for k in b_sys) or st["p6"] != b_sys["p6"]:
        raise l6.Stop(5, "GRESKA: vjerojatnost iznad gornje granice.")
    if max(mcs) <= 3 and (st["p5"] != b_sys["p5"] or st["p51"] != b_sys["p51"]):
        raise l6.Stop(5, "GRESKA: uz najvise 3 zajednicka broja izmedu sustava 5+ i 5+1 moraju biti na granici.")
    say("Usporedbe: %d slucajnih skupova od %d sustava i %d skupova od %d zasebnih kombinacija..." % (
        RAND_SETS, n, RAND_SETS, M))
    rs = L.eval_sets(binary, [[t for s in random_systems(n, K, nosusj, maxc, rng) for t in expand(s)]
                              for _ in range(RAND_SETS)], detail=False)
    rc = L.eval_sets(binary, [L.random_set(M, [], rng) for _ in range(RAND_SETS)], detail=False)
    rs_avg = {k: Fraction(sum(e[k] for e in rs), RAND_SETS) for k in l6.KEYS}
    rc_avg = {k: Fraction(sum(e[k] for e in rc), RAND_SETS) for k in l6.KEYS}

    # backtest (informativno)
    bt, bt_n, bt_from, bt_to = None, 0, "", ""
    hp = d / "history.csv"
    if hp.exists():
        try:
            rows, _ = L.load_history_rows(hp)
            draws = [(m, b) for _, m, b in rows]
            bt = l6.backtest(draws, combos, None)
            bt_n, bt_from, bt_to = len(draws), rows[0][0], rows[-1][0]
        except (L.InputError, IndexError, TypeError, ValueError) as e:
            say("  backtest preskocen: %s" % e)
            bt = None

    # Joker
    jokers, jf, ja, jstake_v = [], None, None, jstake
    if cfg["JOKER_N"]:
        jokers = joker_set(cfg["JOKER_N"], rng)
        jf = joker_formula(jokers)
        if joker_enum(jokers) != jf:
            raise l6.Stop(5, "GRESKA: Joker vjerojatnosti: nabrajanje i formula se ne slazu.")
        if any(len({x[q] for x in jokers}) != len(jokers) for q in range(JD)):
            raise l6.Stop(5, "GRESKA: Joker brojevi nisu razliciti na svakom mjestu.")
        rnd = [joker_formula(["%06d" % rng.randrange(10 ** JD) for _ in range(cfg["JOKER_N"])]) for _ in range(RAND_SETS)]
        ja = [Fraction(sum(r["desno"][k] for r in rnd), RAND_SETS) for k in range(JD)]

    # izlaz
    sus_rows = [[i + 1] + L.from_mask(s) + [mcs[i], "DA" if L.has_consecutive(s) else "NE"]
                for i, s in enumerate(systems)]
    mcc = L.max_common(combos, [])
    kom_rows = [[i + 1] + L.from_mask(t) + [mcc[i], "DA" if L.has_consecutive(t) else "NE", i // comb(K, 6) + 1]
                for i, t in enumerate(combos)]
    sheets = [("sustavi", ["br"] + ["B%d" % i for i in range(1, K + 1)] + ["max_zajednickih", "susjedni"], sus_rows),
              ("kombinacije", L.XLSX_HEADERS + ["sustav"], kom_rows)]
    if jokers:
        sheets.append(("joker", ["br", "joker"], [[i + 1, j] for i, j in enumerate(jokers)]))
    out = d / "kombinacije.xlsx"
    L.write_xlsx_sheets(out, sheets)
    if L.read_combinations_xlsx(out) != combos or [r[1:K + 1] for r in L.read_xlsx(out, "sustavi")[1:]] != \
            [L.from_mask(s) for s in systems]:
        raise l6.Stop(5, "GRESKA: zapisana datoteka ne odgovara izabranom skupu.")
    ctx = {"cfg": cfg, "n": n, "K": K, "M": M, "stake": stake, "joker_stake": jstake_v,
           "when": datetime.now().strftime("%d.%m.%Y. %H:%M"), "st": st, "rs_avg": rs_avg, "rc_avg": rc_avg,
           "b_sys": b_sys, "b_simple": b_simple, "runs": runs, "steps": steps, "ties": ties, "maxc_sys": max(mcs),
           "bt": bt, "bt_n": bt_n, "bt_from": bt_from, "bt_to": bt_to, "joker": jf, "joker_rand": ja,
           "jokers": jokers, "systems": systems}
    rep = build_report(ctx)
    (d / "report.md").write_text(rep, encoding="utf-8")
    say("Izabrano (pokretanje %d, jednako dobrih %d):" % (best["r"], ties))
    for k, name in l6.CRIT:
        say("  %-22s %s   (slucajni sustavi %s; %d zasebnih slucajnih %s)" % (
            name, L.fmt_odds(st[k]) if k == "p6" else pct(st[k]),
            L.fmt_odds(rs_avg[k]) if k == "p6" else pct(rs_avg[k]), M,
            L.fmt_odds(rc_avg[k]) if k == "p6" else pct(rc_avg[k])))
    if jokers:
        say("  Joker: %s" % ", ".join(jokers))
    say("Zapisano: %s, %s (%.0f s)%s" % (out, d / "report.md", time.time() - t_start,
                                        "; " + prize_note if prize_note and not amounts else ""))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Loto 6: N punih sustava (i Joker) za %s" % L.DRAW_LABEL)
    ap.add_argument("--dir", required=True, help="direktorij s config.py (i played.txt, prizes.csv, history.csv)")
    args = ap.parse_args(argv)
    try:
        return run(Path(args.dir).resolve())
    except l6.Stop as e:
        say(e.msg)
        return e.code
    except L.EvalError as e:
        say("NIJE IZRACUNATO: %s." % e)
        return 4


if __name__ == "__main__":
    sys.exit(main())
