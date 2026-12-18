"""Zajednički alati za projekt ej44 (Eurojackpot 5/50 + 2/12, 44 retka).

Sve vjerojatnosti računaju se TOČNO (cjelobrojni brojači / nazivnik ili Fraction).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import subprocess
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
EVALUATOR = os.path.join(HERE, "evaluator")
ANNEAL = os.path.join(HERE, "anneal")

N_MAIN, K_MAIN = 50, 5
N_EURO, K_EURO = 12, 2
MAIN_DRAWS = math.comb(N_MAIN, K_MAIN)          # 2.118.760
EURO_PAIRS = math.comb(N_EURO, K_EURO)          # 66
TOTAL_DRAWS = MAIN_DRAWS * EURO_PAIRS           # 139.838.160

CLASSES = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
# razred -> (glavni pogoci, Euro pogoci)
CLASS_DEF = {
    "I": (5, 2), "II": (5, 1), "III": (5, 0), "IV": (4, 2), "V": (4, 1), "VI": (4, 0),
    "VII": (3, 2), "VIII": (2, 2), "IX": (3, 1), "X": (3, 0), "XI": (1, 2), "XII": (2, 1),
}
DEFAULT_PRIZES_EUR = {
    "I": 10000000, "II": 500000, "III": 50000, "IV": 2000, "V": 130, "VI": 50,
    "VII": 40, "VIII": 15, "IX": 12, "X": 10, "XI": 7, "XII": 6,
}


# ----------------------------------------------------------------------------------------------
# Točne vjerojatnosti za jedan redak (hipergeometrijski)
# ----------------------------------------------------------------------------------------------
def p_main(m: int) -> Fraction:
    """P(točno m glavnih pogodaka) = C(5,m)·C(45,5−m)/C(50,5)."""
    return Fraction(math.comb(K_MAIN, m) * math.comb(N_MAIN - K_MAIN, K_MAIN - m), MAIN_DRAWS)


def p_euro(e: int) -> Fraction:
    """P(točno e Euro pogodaka): 0 -> 45/66, 1 -> 20/66, 2 -> 1/66."""
    return Fraction(math.comb(K_EURO, e) * math.comb(N_EURO - K_EURO, K_EURO - e), EURO_PAIRS)


def p_class(cls: str) -> Fraction:
    m, e = CLASS_DEF[cls]
    return p_main(m) * p_euro(e)


def p_single_any() -> Fraction:
    """Redak dobiva bilo što: glavni>=3, ili glavni=2 i Euro>=1, ili glavni=1 i Euro=2."""
    return (sum(p_main(m) for m in (3, 4, 5))
            + p_main(2) * (p_euro(1) + p_euro(2))
            + p_main(1) * p_euro(2))


def p_single_hi() -> Fraction:
    return sum(p_class(c) for c in CLASSES[:7])


def p_single_iv_plus() -> Fraction:
    return sum(p_class(c) for c in CLASSES[:4])


def cells_single(cls: str) -> int:
    """Broj od 139.838.160 izvlačenja u kojima jedan redak pogađa razred cls."""
    return int(p_class(cls) * TOTAL_DRAWS)


# ----------------------------------------------------------------------------------------------
# Ulazne datoteke
# ----------------------------------------------------------------------------------------------
def load_config(path: str | None = None):
    path = path or os.path.join(HERE, "config.py")
    spec = importlib.util.spec_from_file_location("ej44_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = {
        "N": int(getattr(mod, "N", 44)),
        "cijena_retka": float(getattr(mod, "cijena_retka", 2.0)),
        "CILJ_MIN_BILO_KAKAV_DOBITAK": float(getattr(mod, "CILJ_MIN_BILO_KAKAV_DOBITAK", 0.75)),
        "POKRETANJA_PO_VARIJANTI": int(getattr(mod, "POKRETANJA_PO_VARIJANTI", 20)),
    }
    cfg["ulog"] = float(getattr(mod, "ulog", cfg["N"] * cfg["cijena_retka"]))
    return cfg


def _parse_eur(text: str) -> Decimal:
    t = text.strip().replace(" ", "").replace("€", "")
    if "," in t and "." in t:          # 1.234,56 -> 1234.56
        t = t.replace(".", "").replace(",", ".")
    elif "," in t:
        t = t.replace(",", ".")
    return Decimal(t)


def load_prizes(path: str | None = None) -> dict:
    """prizes.csv: razred,iznos_eur -> {razred: Decimal EUR}."""
    path = path or os.path.join(HERE, "prizes.csv")
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls = row["razred"].strip().upper()
            if cls not in CLASS_DEF:
                raise ValueError(f"nepoznat razred u prizes.csv: {cls}")
            out[cls] = _parse_eur(row["iznos_eur"])
    missing = [c for c in CLASSES if c not in out]
    if missing:
        raise ValueError(f"prizes.csv nema razrede: {missing}")
    return out


def prizes_cents(prizes: dict) -> list[int]:
    return [int((prizes[c] * 100).to_integral_value(ROUND_HALF_UP)) for c in CLASSES]


def eur_to_cents(x: float) -> int:
    return int((Decimal(str(x)) * 100).to_integral_value(ROUND_HALF_UP))


def parse_row(line: str):
    left, sep, right = line.partition("|")
    if not sep:
        raise ValueError(f"redak bez '|': {line!r}")
    main = tuple(int(x) for x in left.split())
    euro = tuple(int(x) for x in right.split())
    return main, euro


def read_rows(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            rows.append(parse_row(s))
    return rows


def load_played(path: str | None = None):
    path = path or os.path.join(HERE, "played.txt")
    if not os.path.exists(path):
        return []
    return [normalize_row(r) for r in read_rows(path)]


def normalize_row(row):
    main, euro = row
    return tuple(sorted(main)), tuple(sorted(euro))


def write_rows(path: str, rows, header: str | None = None):
    with open(path, "w", encoding="utf-8") as f:
        if header:
            for h in header.splitlines():
                f.write(f"# {h}\n")
        for main, euro in rows:
            f.write(" ".join(str(x) for x in sorted(main)) + " | " + " ".join(str(x) for x in sorted(euro)) + "\n")


def format_row(row) -> str:
    main, euro = normalize_row(row)
    return " ".join(f"{x:2d}" for x in main) + " | " + " ".join(f"{x:2d}" for x in euro)


# ----------------------------------------------------------------------------------------------
# FAZA 2: ograde i validacija
# ----------------------------------------------------------------------------------------------
def validate_rows(rows, played=(), n_expected: int | None = None) -> list[str]:
    """Pravila: 5 različitih glavnih 1-50, 2 različita Euro 1-12, bez duplikata među retcima
    i s played.txt; glavni 5-set novog retka ne smije biti jednak glavnom 5-setu odigranog retka."""
    errors = []
    if n_expected is not None and len(rows) != n_expected:
        errors.append(f"očekivano {n_expected} redaka, ima {len(rows)}")
    seen = {}
    played_n = [normalize_row(r) for r in played]
    played_rows = set(played_n)
    played_mains = {m for m, _ in played_n}
    for i, (main, euro) in enumerate(rows, 1):
        if len(main) != 5 or len(set(main)) != 5:
            errors.append(f"redak {i}: treba 5 različitih glavnih brojeva")
        if any((not isinstance(x, int)) or x < 1 or x > 50 for x in main):
            errors.append(f"redak {i}: glavni broj izvan 1-50")
        if len(euro) != 2 or len(set(euro)) != 2:
            errors.append(f"redak {i}: trebaju 2 različita Euro broja")
        if any((not isinstance(x, int)) or x < 1 or x > 12 for x in euro):
            errors.append(f"redak {i}: Euro broj izvan 1-12")
        key = normalize_row((main, euro))
        if key in seen:
            errors.append(f"redak {i}: duplikat retka {seen[key]}")
        seen.setdefault(key, i)
        if key in played_rows:
            errors.append(f"redak {i}: jednak odigranom retku")
        if key[0] in played_mains:
            errors.append(f"redak {i}: glavni 5-set jednak glavnom 5-setu odigranog retka")
    return errors


def usage(rows):
    um = {n: 0 for n in range(1, 51)}
    ue = {n: 0 for n in range(1, 13)}
    for main, euro in rows:
        for x in main:
            um[x] += 1
        for x in euro:
            ue[x] += 1
    return um, ue


def dispersion(rows) -> dict:
    """Mjere raspršenosti: korištenje brojeva, preklapanja, ponovljeni parovi."""
    um, ue = usage(rows)
    n = len(rows)
    ov = []
    hist = {}
    for i in range(n):
        si = set(rows[i][0])
        for j in range(i + 1, n):
            k = len(si & set(rows[j][0]))
            ov.append(k)
            hist[k] = hist.get(k, 0) + 1
    pair_count = {}
    for main, _ in rows:
        ms = sorted(main)
        for a in range(5):
            for b in range(a + 1, 5):
                pair_count[(ms[a], ms[b])] = pair_count.get((ms[a], ms[b]), 0) + 1
    repeated_main_pairs = sum(1 for v in pair_count.values() if v >= 2)
    excess_main_pairs = sum(v - 1 for v in pair_count.values() if v >= 2)
    epairs = {}
    for _, euro in rows:
        e = tuple(sorted(euro))
        epairs[e] = epairs.get(e, 0) + 1
    repeated_euro_pairs = sum(1 for v in epairs.values() if v >= 2)
    excess_euro_pairs = sum(v - 1 for v in epairs.values() if v >= 2)
    euro_overlap = {}
    for i in range(n):
        for j in range(i + 1, n):
            k = len(set(rows[i][1]) & set(rows[j][1]))
            euro_overlap[k] = euro_overlap.get(k, 0) + 1
    return {
        "main_usage": um,
        "euro_usage": ue,
        "main_usage_spread": max(um.values()) - min(um.values()),
        "euro_usage_spread": max(ue.values()) - min(ue.values()),
        "max_main_overlap": max(ov) if ov else 0,
        "mean_main_overlap": (sum(ov) / len(ov)) if ov else 0.0,
        "main_overlap_hist": dict(sorted(hist.items())),
        "repeated_main_pairs": repeated_main_pairs,
        "excess_main_pairs": excess_main_pairs,
        "repeated_euro_pairs": repeated_euro_pairs,
        "excess_euro_pairs": excess_euro_pairs,
        "euro_overlap_hist": dict(sorted(euro_overlap.items())),
        "is_packing": (max(ov) if ov else 0) <= 1,
    }


def dispersion_ok(rows) -> bool:
    """Tvrda ograda raspršenosti: razlike u korištenju <= 1 (glavni i Euro), nema ponovljenih Euro parova."""
    d = dispersion(rows)
    return d["main_usage_spread"] <= 1 and d["euro_usage_spread"] <= 1 and d["repeated_euro_pairs"] == 0


# ----------------------------------------------------------------------------------------------
# Pokretanje C evaluatora
# ----------------------------------------------------------------------------------------------
def run_evaluator(rows_or_path, prizes_c: list[int] | None = None, threshold_c: int | None = None,
                  threads: int | None = None) -> dict:
    if prizes_c is None:
        prizes_c = prizes_cents(load_prizes())
    if threshold_c is None:
        threshold_c = eur_to_cents(load_config()["ulog"])
    tmp = None
    if isinstance(rows_or_path, str):
        path = rows_or_path
    else:
        fd, tmp = tempfile.mkstemp(suffix=".txt", prefix="ej44_")
        os.close(fd)
        write_rows(tmp, rows_or_path)
        path = tmp
    try:
        cmd = [EVALUATOR, path, "--prizes", ",".join(str(c) for c in prizes_c),
               "--threshold", str(threshold_c)]
        if threads:
            cmd += ["--threads", str(threads)]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
        res = json.loads(out)
    finally:
        if tmp:
            os.unlink(tmp)
    if res["any_pass1"] != res["any_pass2"]:
        raise RuntimeError("evaluator: prolaz 1 i prolaz 2 daju različit P(bilo kakav dobitak)")
    return res


def probs_from_eval(res: dict) -> dict:
    T = res["total_draws"]
    return {
        "any": Fraction(res["any_pass1"], T),
        "ret": Fraction(res["ret"], T),
        "hi": Fraction(res["hi_I_VII"], T),
        "iv": Fraction(res["iv_or_better"], T),
        "jackpot": Fraction(res["jackpot_I"], T),
    }


def hr_num(x, decimals: int = 2) -> str:
    """Hrvatski zapis broja: tisućice točkom, decimale zarezom."""
    s = f"{float(x):,.{decimals}f}"
    return s.replace(",", "\u2009").replace(".", ",").replace("\u2009", ".")


def pct(x, digits: int = 4) -> str:
    return hr_num(float(x) * 100, digits) + " %"


def one_in(x) -> str:
    x = Fraction(x)
    if x == 0:
        return "nikad"
    v = 1 / x
    return "1 : " + (hr_num(v, 2) if v < 1e5 else hr_num(v, 0))
