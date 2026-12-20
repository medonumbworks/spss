"""l6lib.py - zajednicki kod za l6.py, check.py i tests.py (Loto 6: 6 od 45 + dopunski).

Sve vjerojatnosti racuna C evaluator (l6eval.c) tocno, preko svih 8.145.060 glavnih
izvlacenja x 39 dopunskih = 317.657.340 jednako vjerojatnih ishoda. Ovdje su ucitavanje
ulaza, pokretanje C programa, provjere pravila, formatiranje i xlsx (samo standardna
biblioteka). Sva slucajnost u Pythonu ide kroz modul secrets.
"""
import ast
import csv
import io
import os
import re
import secrets
import shutil
import subprocess
import zipfile
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

PROJECT_DIR = Path(__file__).resolve().parent

NN = 45
KK = 6
NDRAWS = 8_145_060          # C(45, 6)
NBON = 39                   # dopunski se izvlaci iz preostalih 39
NOUT = NDRAWS * NBON        # 317.657.340 jednako vjerojatnih ishoda
DRAW_LABEL = "nedjelja 20.12.2026"
GAME = "Loto 6"

# razredi dobitaka, redoslijed kao u prizes.csv i u C evaluatoru
# (5+1 = 5 pogodaka, a dopunski je sesti broj kombinacije)
CLASSES = ["6", "5+1", "5", "4", "3"]

# Faza 1: ocekivani brojevi za jednu kombinaciju, u glavnim izvlacenjima (od 8.145.060)
SINGLE_EXPECTED = {
    "bilo koji dobitak": 194_130,   # 3+ pogotka
    "4+": 11_350,
    "5+": 235,
    "6": 1,
    "5+1": 6,                       # 234 ishoda (5 pogodaka x tocno 1 dopunski) / 39
    "3": 182_780,
}

# parametri pretrage (vidi l6eval.c, nacin rada sa)
SA_SAMPLE = 1988 * 4096       # 8.142.848 razlicitih glavnih izvlacenja = 99,97 % svih 8.145.060
                              # (visekratnik od 4096; s uzorkom od 2^20 pretraga se prilagodi
                              # slucajnosti uzorka: tocni P(4+) za N = 200 bio je 0,04 pp nizi)
SA_W5 = 100_000              # tezina V5 > najveca moguca promjena V4 jednim potezom => leksikografski
SA_EPSA = 1e-6               # tezina VA < 1 / najveca promjena VA jednim potezom => leksikografski
SA_T0F = 0.3
SA_T1 = 0.5
SA_POLISH = 3
SA_IMULT = 100_000            # iteracije kaljenja pocetnog skupa = SA_IMULT * N (najvise 2e10 / N)
SA_W3 = 2_000
SA_INIT_T0 = 30.0
SA_RUNS = 20
TIE_PP = Fraction(1, 1_000_000)   # 0,0001 postotnog boda = 1e-6
N_MAX = 1000


class InputError(Exception):
    """Neispravan ulaz koji korisnik mora ispraviti."""


class EvalError(Exception):
    """C program se ne moze prevesti ili pokrenuti."""


# ----------------------------------------------------------------------------- maske
def to_mask(nums):
    m = 0
    for x in nums:
        m |= 1 << (x - 1)
    return m


def from_mask(m):
    return [i + 1 for i in range(NN) if (m >> i) & 1]


def popcount(x):
    return bin(x).count("1")


def has_consecutive(m):
    return (m & (m >> 1)) != 0


def fmt_combo(m, sep=" "):
    return sep.join("%02d" % x for x in from_mask(m))


# ----------------------------------------------------------------------------- config.py
CONFIG_TEMPLATE = '''# config.py - ulaz za l6.py (Loto 6, izvlacenje {draw})
# Upisite N, CIJENA i BUDZET_EUR, spremite i ponovno pokrenite:  python3 l6.py
N = None               # broj novih kombinacija (cijeli broj >= 1)
CIJENA = None          # cijena jedne kombinacije u EUR (prema uplatnom mjestu / lutrija.hr)
BUDZET_EUR = None      # najvise EUR za nove kombinacije; mora vrijediti N * CIJENA <= BUDZET_EUR
PRAG_VELIKI = 10000    # prag velikog dobitka u EUR, za P(ukupni dobitak >= PRAG_VELIKI)
BEZ_SUSJEDNIH = True   # nijedna nova kombinacija nema dva uzastopna broja (npr. 14 i 15)
MAX_ZAJEDNICKIH = 3    # najvise zajednickih brojeva izmedu dviju kombinacija (novih i iz played.txt)
'''.format(draw=DRAW_LABEL)

REQUIRED = ("N", "CIJENA", "BUDZET_EUR")
CONFIG_DEFAULTS = {"PRAG_VELIKI": 10000, "BEZ_SUSJEDNIH": True, "MAX_ZAJEDNICKIH": 3}
_UNFILLED = object()


def _parse_config_text(text):
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise InputError("config.py nije ispravan Python (redak %s): %s" % (e.lineno, e.msg))
    vals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name, value = node.target.id, node.value
        else:
            continue
        try:
            vals[name] = ast.literal_eval(value)
        except ValueError:
            vals[name] = _UNFILLED          # npr. "N = __" ili izraz: smatra se neupisanim
    return vals


def _number(name, v, minimum, strict):
    if isinstance(v, bool) or not isinstance(v, (int, float, Decimal)):
        raise InputError("%s mora biti broj (sada: %r)" % (name, v))
    d = Decimal(str(v))
    if not d.is_finite() or (d <= minimum if strict else d < minimum):
        raise InputError("%s mora biti %s %s (sada: %s)" % (name, ">" if strict else ">=", minimum, v))
    return d


def load_config(path):
    """Vraca (cfg, nedostaje). cfg je None ako datoteka ne postoji."""
    path = Path(path)
    if not path.exists():
        return None, list(REQUIRED)
    vals = _parse_config_text(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if vals.get(k, None) in (None, _UNFILLED)]
    if missing:
        return vals, missing
    cfg = {}
    n = vals["N"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise InputError("N mora biti cijeli broj >= 1 (sada: %r)" % (n,))
    if n > N_MAX:
        raise InputError("N = %d: podrzano je najvise N = %d (vrijeme pretrage i izvedivost pravila)" % (n, N_MAX))
    cfg["N"] = n
    cfg["BUDZET_EUR"] = _number("BUDZET_EUR", vals["BUDZET_EUR"], 0, False)
    cfg["CIJENA"] = _number("CIJENA", vals["CIJENA"], 0, True)
    for k, dv in CONFIG_DEFAULTS.items():
        v = vals.get(k, dv)
        if v is _UNFILLED:
            raise InputError("%s nije upisan (zadano: %r)" % (k, dv))
        cfg[k] = v
    cfg["PRAG_VELIKI"] = _number("PRAG_VELIKI", cfg["PRAG_VELIKI"], 0, True)
    if not isinstance(cfg["BEZ_SUSJEDNIH"], bool):
        raise InputError("BEZ_SUSJEDNIH mora biti True ili False (sada: %r)" % (cfg["BEZ_SUSJEDNIH"],))
    mz = cfg["MAX_ZAJEDNICKIH"]
    if isinstance(mz, bool) or not isinstance(mz, int) or not 0 <= mz <= KK - 1:
        raise InputError("MAX_ZAJEDNICKIH mora biti cijeli broj 0..%d (sada: %r)" % (KK - 1, mz))
    cfg["defaults_used"] = [k for k in CONFIG_DEFAULTS if k not in vals]
    return cfg, []


def euro_cents(d):
    """Decimal EUR -> cijeli centi (zaokruzeno na cent)."""
    return int((Decimal(d) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


# ----------------------------------------------------------------------------- prizes.csv
PRIZES_TEMPLATE = "razred,iznos_eur\n" + "".join("%s,\n" % c for c in CLASSES)


def parse_amount(text):
    """Iznos u EUR -> Decimal (prazno -> None). Prihvaca 1234,56  1.234,56  1234.56  10.000  12 500 EUR."""
    s = text.strip()
    for junk in ("€", "EUR", "eur", "Eur", " ", "\u00a0", "\u202f", "'", '"'):
        s = s.replace(junk, "")
    if s == "":
        return None
    if not re.fullmatch(r"[0-9.,]+", s):
        raise ValueError("neispravan iznos: %r" % text)
    if "," in s and "." in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        s = s.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "," in s:
        s = s.replace(",", "") if s.count(",") > 1 else s.replace(",", ".")
    elif "." in s:
        whole, _, frac = s.partition(".")
        if s.count(".") > 1 or (len(frac) == 3 and whole not in ("", "0") and len(whole) <= 3):
            s = s.replace(".", "")      # tocka kao razdjelnik tisuca: 10.000 = deset tisuca
    try:
        d = Decimal(s)
    except InvalidOperation:
        raise ValueError("neispravan iznos: %r" % text)
    return d


def _norm_class(c):
    return c.strip().replace(" ", "").replace("\u00a0", "")


def load_prizes(path):
    """Vraca (iznosi_u_centima ili None, poruke). Iznosi: dict razred -> centi."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return None, ["prizes.csv je prazan"]
    delim = ";" if ";" in lines[0] else ","
    seen, msgs = {}, []
    for row in csv.reader(lines, delimiter=delim):
        if not row:
            continue
        cls = _norm_class(row[0])
        if cls.lower() == "razred":
            continue
        if cls not in CLASSES:
            raise InputError("prizes.csv: nepoznat razred %r (dopusteno: %s)" % (row[0], ", ".join(CLASSES)))
        if cls in seen:
            raise InputError("prizes.csv: razred %s naveden dvaput" % cls)
        amount_text = (delim.join(row[1:])) if len(row) > 1 else ""
        try:
            d = parse_amount(amount_text)
        except ValueError as e:
            raise InputError("prizes.csv, razred %s: %s" % (cls, e))
        if d is not None and d < 0:
            raise InputError("prizes.csv, razred %s: iznos ne smije biti negativan" % cls)
        seen[cls] = d
    missing = [c for c in CLASSES if seen.get(c) is None]
    if missing:
        msgs.append("prizes.csv nema iznose za razrede: %s" % ", ".join(missing))
        return None, msgs
    return {c: euro_cents(seen[c]) for c in CLASSES}, msgs


# ----------------------------------------------------------------------------- played.txt
PLAYED_TEMPLATE = "# vec uplacene kombinacije za isto izvlacenje, jedna po retku, npr.: 3 11 19 27 36 44\n"


def parse_combo_line(line, where):
    parts = [p for p in re.split(r"[\s,;]+", line.strip()) if p]
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        raise InputError("%s: ocekivano %d cijelih brojeva, dobiveno %r" % (where, KK, line.strip()))
    if len(nums) != KK:
        raise InputError("%s: ocekivano %d brojeva, dobiveno %d" % (where, KK, len(nums)))
    if any(not 1 <= x <= NN for x in nums):
        raise InputError("%s: brojevi moraju biti 1-%d" % (where, NN))
    if len(set(nums)) != KK:
        raise InputError("%s: brojevi u kombinaciji se ponavljaju" % where)
    return to_mask(nums)


def load_played(path):
    path = Path(path)
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        out.append(parse_combo_line(line, "played.txt, redak %d" % i))
    return out


# ----------------------------------------------------------------------------- history.csv
def load_history_rows(path):
    """Prosla izvlacenja: po retku 6 brojeva i dopunski; ostale celije (npr. datum) su oznaka retka.
    Vraca (lista (oznaka, maska, dopunski), broj preskocenih redaka)."""
    rows, skipped = [], 0
    text = Path(path).read_text(encoding="utf-8-sig")
    delim = ";" if ";" in text.split("\n", 1)[0] else ","
    for row in csv.reader(io.StringIO(text), delimiter=delim):
        cells = [c.strip() for c in row if c.strip()]
        if not cells:
            continue
        nums = [int(c) for c in cells if re.fullmatch(r"\d{1,2}", c)]
        if not nums:
            continue                    # zaglavlje ili tekst
        if len(nums) != KK + 1:
            skipped += 1
            continue
        main, b = nums[:KK], nums[KK]
        if len(set(main)) != KK or any(not 1 <= x <= NN for x in nums) or b in main:
            skipped += 1
            continue
        label = " ".join(c for c in cells if not re.fullmatch(r"\d{1,2}", c))
        rows.append((label, to_mask(main), b))
    return rows, skipped


def load_history(path):
    """Kao load_history_rows, bez oznaka: (lista (maska, dopunski), broj preskocenih redaka)."""
    rows, skipped = load_history_rows(path)
    return [(m, b) for _, m, b in rows], skipped


# ----------------------------------------------------------------------------- razredi
def classify(ticket, draw, bonus):
    """Razred kombinacije za izvlacenje (draw = maska 6 brojeva, bonus = broj 1-45); None = nista."""
    k = popcount(ticket & draw)
    plus = (ticket >> (bonus - 1)) & 1 == 1
    if k == 6:
        return "6"
    if k == 5:
        return "5+1" if plus else "5"
    if k in (4, 3):
        return str(k)
    return None


# ----------------------------------------------------------------------------- C evaluator
C_FLAGS = ["-O3", "-march=native", "-fopenmp"]


def ensure_binary(quiet=False, name="l6eval"):
    """Prevodi name.c (zadano l6eval.c; gcc -O3 -march=native -fopenmp) ako binarna datoteka ne postoji ili je
    starija od izvora."""
    src = PROJECT_DIR / (name + ".c")
    out = PROJECT_DIR / "build" / name
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise EvalError("nema C prevoditelja (gcc); instalirajte gcc s podrskom za OpenMP")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cc] + C_FLAGS + ["-o", str(out), str(src), "-lm"]
    if not quiet:
        print("Prevodim %s:" % src.name, " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise EvalError("prevodenje nije uspjelo:\n" + p.stderr.strip())
    return out


def run_c(binary, mode, text):
    p = subprocess.run([str(binary), mode], input=text, capture_output=True, text=True)
    if p.returncode != 0:
        raise EvalError("%s %s nije uspio (kod %d): %s" % (Path(binary).name, mode, p.returncode, p.stderr.strip()))
    return p.stdout


def amounts_vector(amounts):
    return [amounts[c] for c in CLASSES]


def eval_sets(binary, sets, amounts=None, stake_c=0, prag_c=0, detail=True):
    """Tocna evaluacija svakog skupa preko svih 317.657.340 ishoda.
    Vraca listu rjecnika s brojevima ishoda (cijeli brojevi)."""
    head = "%d %d" % (1 if detail else 0, 1 if amounts else 0)
    if amounts:
        head += " " + " ".join(str(a) for a in amounts_vector(amounts)) + " %d %d" % (stake_c, prag_c)
    parts = [head, str(len(sets))]
    for s in sets:
        parts.append(str(len(s)))
        parts.append(" ".join(str(m) for m in s))
    out = run_c(binary, "eval", "\n".join(parts) + "\n")
    res = []
    keys = ["any", "p4", "p5", "p51", "p6", "ge_stake", "ge_prag", "sum"]
    for line in out.splitlines():
        f = line.split()
        if not f or f[0] != "STATS":
            continue
        d = {k: int(v) for k, v in zip(keys, f[2:2 + len(keys)])}
        h0 = 2 + len(keys)
        d["H"] = [int(v) for v in f[h0:h0 + KK + 1]]
        d["secs"] = float(f[h0 + KK + 1])
        d["n"] = len(sets[len(res)])
        res.append(d)
    if len(res) != len(sets):
        raise EvalError("l6eval eval: neocekivan izlaz")
    return res


def new_seed():
    while True:
        s = [secrets.randbits(64) for _ in range(4)]
        if any(s):
            return s


def sa_steps(n):
    return min(2000, max(400, 10 * n))


def run_sa(binary, n, played, nosusj, maxc, seeds, steps=None, mode="sa"):
    """Pokrece len(seeds) neovisnih pretraga (paralelno u C-u). Vraca listu (info, maske)."""
    steps = sa_steps(n) if steps is None else steps
    head = "%d %d %d %d %d %d %d %r %r %r %r %d %d %d %r" % (
        n, len(played), len(seeds), SA_SAMPLE, steps, 1 if nosusj else 0, maxc, float(SA_W5), SA_EPSA,
        SA_T0F, SA_T1, SA_POLISH, SA_IMULT, SA_W3, SA_INIT_T0)
    parts = [head, " ".join(str(m) for m in played)] + [" ".join(str(x) for x in s) for s in seeds]
    out = run_c(binary, mode, "\n".join(parts) + "\n")
    infos, sets = {}, {}
    for line in out.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "RUN":
            r = int(f[1])
            infos[r] = {
                "fail": int(f[3]), "viol": int(f[5]), "pen": int(f[7]),
                "V0": tuple(int(x) for x in f[9:12]), "V1": tuple(int(x) for x in f[13:16]),
                "moves": int(f[19]), "polish": int(f[21]), "check": int(f[23]), "secs": float(f[25]),
                "seed": seeds[r],
            }
        elif f[0] == "SET":
            sets[int(f[1])] = [int(x) for x in f[2:]]
    if len(infos) != len(seeds):
        raise EvalError("l6eval %s: neocekivan izlaz" % mode)
    return [(infos[r], sets[r]) for r in range(len(seeds))]


def pairs_table(binary):
    out = run_c(binary, "pairs", "")
    tab = {}
    for line in out.splitlines():
        f = line.split()
        if f and f[0] == "PAIR":
            tab[int(f[1])] = (int(f[2]), int(f[3]), int(f[4]))
    return tab


def classify_c(binary, tickets, outcomes):
    codes = [None, "6", "5+1", "5", "4", "3"]
    parts = [str(len(tickets)), " ".join(str(t) for t in tickets), str(len(outcomes))]
    parts += ["%d %d" % (d, b - 1) for d, b in outcomes]
    out = run_c(binary, "classify", "\n".join(parts) + "\n")
    return [[codes[int(x)] for x in line.split()[1:]] for line in out.splitlines() if line.startswith("C")]


# ----------------------------------------------------------------------------- pravila (Faza 2)
def rule_violations(combos, played, nosusj, maxc):
    """Popis krsenja pravila za nove kombinacije (prema sebi i prema played)."""
    v = []
    for i, m in enumerate(combos):
        if popcount(m) != KK or m >> NN:
            v.append("kombinacija %d nema %d razlicitih brojeva 1-%d" % (i + 1, KK, NN))
        if nosusj and has_consecutive(m):
            v.append("kombinacija %d ima susjedne brojeve" % (i + 1))
        for j in range(i + 1, len(combos)):
            c = popcount(m & combos[j])
            if c == KK:
                v.append("kombinacije %d i %d su iste" % (i + 1, j + 1))
            elif c > maxc:
                v.append("kombinacije %d i %d dijele %d brojeva" % (i + 1, j + 1, c))
        for j, p in enumerate(played):
            c = popcount(m & p)
            if c == KK:
                v.append("kombinacija %d je vec uplacena (played.txt, %d.)" % (i + 1, j + 1))
            elif c > maxc:
                v.append("kombinacija %d dijeli %d brojeva s uplacenom %d." % (i + 1, c, j + 1))
    return v


def max_common(combos, played):
    """Za svaku novu kombinaciju: najvise zajednickih brojeva s bilo kojom drugom (nove i uplacene)."""
    res = []
    for i, m in enumerate(combos):
        best = 0
        for j, o in enumerate(combos):
            if j != i:
                best = max(best, popcount(m & o))
        for p in played:
            best = max(best, popcount(m & p))
        res.append(best)
    return res


# dorada (sustav.c, nacin refine): kaljenje s tocnim brojacima preko svih 8.145.060 glavnih izvlacenja na
# razini "bilo koji dobitak" (3+), uz P(5+) i P(4+) koji se ne smiju smanjiti, pa leksikografsko poliranje
REFINE_MAX_N = 50             # dorada samo do ovog N (svaki korak je oko milijun pristupa brojacima)
REFINE_STEPS_PER_COMBO = int(os.environ.get("L6_REFINE_STEPS", "250"))  # koraka kaljenja po kombinaciji
                              # (L6_REFINE_STEPS samo za brze testove; zadano 250)
REFINE_T0 = 500.0             # temperature u glavnim izvlacenjima: novi par kombinacija sa zajednickim brojem
REFINE_T1 = 5.0               # kosta oko 3.300 izvlacenja s 3+, jedan "pravi trokut" donosi 64


def run_refine(sbin, starts, played, nosusj, maxc, seeds, steps=None, t0=REFINE_T0, t1=REFINE_T1):
    """Dorada skupova starts (svaki lista od N maski) u sustav.c (nacin refine), paralelno. Uplacene (played)
    su fiksne: ulaze u brojace i u pravila, ali se ne mijenjaju. Vraca listu rjecnika: V = (V5, V4, V3)
    portfelja u glavnim izvlacenjima, V3_0 (prije dorade), moves, polish, secs, ok, set."""
    n = len(starts[0])
    steps = REFINE_STEPS_PER_COMBO * n if steps is None else steps
    head = "%d %d %d %d %d %d %d %r %r" % (n, KK, len(played), len(starts), steps, 1 if nosusj else 0, maxc,
                                         float(t0), float(t1))
    parts = [head, " ".join(str(m) for m in played)]
    parts += [" ".join(str(x) for x in list(seed) + list(st)) for seed, st in zip(seeds, starts)]
    out = run_c(sbin, "refine", "\n".join(parts) + "\n").splitlines()
    res = []
    for a, b in zip(out[0::2], out[1::2]):
        f, g = a.split(), b.split()
        if f[0] != "RUN" or g[0] != "SYS" or int(f[1]) != len(res) or len(g) != n + 1:
            raise EvalError("sustav refine: neocekivan izlaz")
        res.append({"V": (int(f[2]), int(f[3]), int(f[4])), "V3_0": int(f[5]), "moves": int(f[6]),
                    "polish": int(f[7]), "secs": float(f[8]), "ok": f[9] == "1", "set": [int(x) for x in g[1:]]})
    if len(res) != len(starts):
        raise EvalError("sustav refine: %d od %d pokretanja" % (len(res), len(starts)))
    return res


def relabel_no_consecutive(combos, rng=None, tries=20, budget=200_000):
    """Preimenovanje brojeva (permutacija 1..45) nakon kojeg nijedna kombinacija nema dva uzastopna broja.
    Trazi se poredak v1..v45 svih brojeva u kojem v_k i v_k+1 nikad nisu u istoj kombinaciji (Hamiltonov put
    u komplementu grafa "u istoj kombinaciji"); broj v_k postaje k. Izvlacenje je simetricno na svaku
    permutaciju brojeva, pa su sve vjerojatnosti nakon preimenovanja iste (zajednicki brojevi parova ostaju).
    Slucajni izbori iz secrets. Vraca (nove maske, rjecnik staro -> novo) ili None."""
    rng = rng or secrets.SystemRandom()
    full = (1 << NN) - 1
    co = [0] * (NN + 1)                       # co[x]: brojevi iz istih kombinacija kao x (ukljucujuci x)
    for m in combos:
        for x in from_mask(m):
            co[x] |= m
    for x in range(1, NN + 1):
        co[x] |= 1 << (x - 1)
    for _ in range(tries):
        left = [budget]

        def ext(path, used):
            if len(path) == NN:
                return path
            free = full & ~(used | co[path[-1]])
            cand = [y for y in range(1, NN + 1) if (free >> (y - 1)) & 1]
            rng.shuffle(cand)
            cand.sort(key=lambda y: popcount(full & ~(used | co[y])))   # Warnsdorff: najmanje nastavaka prvo
            for y in cand:
                left[0] -= 1
                if left[0] < 0:
                    return None
                r = ext(path + [y], used | (1 << (y - 1)))
                if r:
                    return r
            return None

        s0 = rng.randrange(1, NN + 1)
        path = ext([s0], 1 << (s0 - 1))
        if path:
            new = {v: k + 1 for k, v in enumerate(path)}
            masks = [to_mask(new[x] for x in from_mask(m)) for m in combos]
            if any(has_consecutive(m) for m in masks):
                raise AssertionError("preimenovanje: ostali su susjedni brojevi")
            return masks, new
    return None


CANDIDATES_FILE = "kandidati.txt"


def load_candidates(path, n):
    """Dodatni pocetni skupovi (npr. iz konstrukcije, vidi konstrukcija.py): po n redaka (kombinacija) u skupu,
    skupovi odvojeni praznim retkom; redak koji pocinje s # je komentar. Vraca listu skupova (liste maski)."""
    sets, cur = [], []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        if not line.strip():
            if cur:
                sets.append(cur)
                cur = []
            continue
        cur.append(parse_combo_line(line, "%s, redak %d" % (Path(path).name, i)))
    if cur:
        sets.append(cur)
    for k, st in enumerate(sets, 1):
        if len(st) != n:
            raise InputError("%s: skup %d ima %d kombinacija, a N = %d" % (Path(path).name, k, len(st), n))
    return sets


def random_set(n, exclude, rng=None):
    """n razlicitih slucajnih kombinacija (secrets), bez kombinacija iz exclude."""
    rng = rng or secrets.SystemRandom()
    out, seen = [], set(exclude)
    while len(out) < n:
        m = to_mask(rng.sample(range(1, NN + 1), KK))
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


# ----------------------------------------------------------------------------- izbor (leksikografski)
def lexi_select(cands, keys=("p5", "p4", "any"), tol=TIE_PP, chooser=secrets.choice):
    """cands: lista (rezultat, ...). Leksikografski po keys; razlika < tol (u vjerojatnosti) = jednako.
    Medu jednako dobrima bira secrets. Vraca (izabrani, broj jednako dobrih)."""
    pool = list(cands)
    for k in keys:
        best = max(c[0][k] for c in pool)
        pool = [c for c in pool if Fraction(best - c[0][k], NOUT) < tol]
    return chooser(pool), len(pool)


# ----------------------------------------------------------------------------- formatiranje
def fmt_int(n):
    s = "{:,}".format(int(n))
    return s.replace(",", ".")


def _fmt_dec(x, decimals):
    q = Decimal(x.numerator) / Decimal(x.denominator) if isinstance(x, Fraction) else Decimal(x)
    q = q.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    sign = "-" if q < 0 else ""
    q = abs(q)
    whole, _, frac = format(q, "f").partition(".")
    out = sign + fmt_int(int(whole))
    return out + ("," + frac if decimals > 0 else "")


def fmt_pct(p):
    """Vjerojatnost (Fraction) -> postotak s decimalnim zarezom: 2,3834 %  0,11251 %."""
    pct = Fraction(p) * 100
    if pct == 0:
        return "0 %"
    if pct >= 1:
        dec = 4
        s = _fmt_dec(pct, dec)
        while s.startswith("100,") and pct < 100 and dec < 12:
            dec += 1
            s = _fmt_dec(pct, dec)
        return s + " %"
    # ispod 1 %: 5 znacajnih znamenki (0,12098 %)
    dec, t = 5, pct
    while t < Fraction(1, 10):
        t *= 10
        dec += 1
    return _fmt_dec(pct, dec) + " %"


def fmt_pp(d):
    """Razlika vjerojatnosti (Fraction) u postotnim bodovima, s predznakom; tocna nula je '0 pp',
    a razlike manje od 0,0001 pp prikazuju se s dvije znacajne znamenke."""
    v = Fraction(d) * 100
    if v == 0:
        return "0 pp"
    dec, t = 4, abs(v)
    while t < Fraction(1, 1000) and dec < 14:
        t *= 10
        dec += 1
    s = _fmt_dec(v, dec)
    return ("+" + s if v > 0 else s) + " pp"


def fmt_eur(d):
    return _fmt_dec(Decimal(d), 2) + " EUR"


def fmt_odds(count):
    """Broj povoljnih ishoda -> '1 : X'."""
    if count == 0:
        return "0"
    x = Fraction(NOUT, count)
    return "1 : " + _fmt_dec(x, 0 if x >= 100 else 2)


# ----------------------------------------------------------------------------- xlsx (bez openpyxl)
def _col(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


_CT_HEAD = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>')
_CT_SHEET = ('<Override PartName="/xl/worksheets/sheet%d.xml" '
             'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
_CT_TAIL = ('<Override PartName="/xl/styles.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            '</Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
         'Target="xl/workbook.xml"/>'
         '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
         'Target="docProps/core.xml"/>'
         '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" '
         'Target="docProps/app.xml"/>'
         '</Relationships>')
_WB_RELS_HEAD = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">')
_WB_RELS_SHEET = ('<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                  'Target="worksheets/sheet%d.xml"/>')
_WB_RELS_TAIL = ('<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
                 'Target="styles.xml"/>'
                 '</Relationships>')
_STYLES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
           '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
           '<fonts count="2"><font><sz val="11"/><name val="Calibri"/><family val="2"/></font>'
           '<font><b/><sz val="11"/><name val="Calibri"/><family val="2"/></font></fonts>'
           '<fills count="2"><fill><patternFill patternType="none"/></fill>'
           '<fill><patternFill patternType="gray125"/></fill></fills>'
           '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
           '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
           '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
           '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs>'
           '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
           '</styleSheet>')
_APP = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        '<Application>l6</Application></Properties>')


def write_xlsx(path, sheet_name, headers, rows):
    """Jedan list, bez formula: brojevi kao brojevi, tekst kao inline tekst."""
    write_xlsx_sheets(path, [(sheet_name, headers, rows)])


def _sheet_xml(headers, rows):
    def cell(ref, v, style=0):
        st = ' s="%d"' % style if style else ""
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return '<c r="%s" t="inlineStr"%s><is><t>%s</t></is></c>' % (ref, st, escape(str(v)))
        return '<c r="%s"%s><v>%s</v></c>' % (ref, st, v)

    allrows = [list(headers)] + [list(r) for r in rows]
    ncol = len(headers)
    xml = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
           '<dimension ref="A1:%s%d"/>' % (_col(ncol - 1), len(allrows)),
           '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" '
           'state="frozen"/></sheetView></sheetViews><sheetFormatPr defaultRowHeight="15"/><sheetData>']
    for ri, r in enumerate(allrows, 1):
        xml.append('<row r="%d">' % ri)
        for ci, v in enumerate(r):
            xml.append(cell("%s%d" % (_col(ci), ri), v, 1 if ri == 1 else 0))
        xml.append("</row>")
    xml.append("</sheetData></worksheet>")
    return "".join(xml)


def write_xlsx_sheets(path, sheets):
    """Vise listova [(ime, zaglavlje, retci), ...], bez formula: brojevi kao brojevi, tekst kao inline tekst."""
    if not sheets:
        raise ValueError("barem jedan list")
    names = [str(n) for n, _, _ in sheets]
    if len(set(names)) != len(names) or any(not n or len(n) > 31 or re.search(r"[\\/?*\[\]:]", n) for n in names):
        raise ValueError("neispravna imena listova: %r" % (names,))
    k = len(sheets)
    ct = _CT_HEAD + "".join(_CT_SHEET % (i + 1) for i in range(k)) + _CT_TAIL
    rels = _WB_RELS_HEAD + "".join(_WB_RELS_SHEET % (i + 1, i + 1) for i in range(k)) + _WB_RELS_TAIL % (k + 1)
    wb = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
          '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
          '<sheets>%s</sheets></workbook>' % "".join('<sheet name="%s" sheetId="%d" r:id="rId%d"/>'
                                                     % (escape(n), i + 1, i + 1) for i, n in enumerate(names)))
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            '<dc:title>kombinacije</dc:title><dc:creator>l6</dc:creator></cp:coreProperties>')
    tmp = Path(str(path) + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("docProps/core.xml", core)
        z.writestr("docProps/app.xml", _APP)
        z.writestr("xl/workbook.xml", wb)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        z.writestr("xl/styles.xml", _STYLES)
        for i, (_, headers, rows) in enumerate(sheets):
            z.writestr("xl/worksheets/sheet%d.xml" % (i + 1), _sheet_xml(headers, rows))
    os.replace(tmp, path)


_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
       "pr": "http://schemas.openxmlformats.org/package/2006/relationships"}


def read_xlsx(path, sheet_name=None):
    """Cita list (zadani: prvi) u listu redaka; razumije inline i dijeljene tekstove (i nakon spremanja u Excelu)."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = wb.findall("m:sheets/m:sheet", _NS)
        if not sheets:
            raise InputError("%s: nema listova" % path)
        sh = sheets[0]
        if sheet_name is not None:
            match = [s for s in sheets if s.get("name") == sheet_name]
            if not match:
                raise InputError("%s: nema lista %r" % (path, sheet_name))
            sh = match[0]
        rid = sh.get("{%s}id" % _NS["r"])
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = [r.get("Target") for r in rels.findall("pr:Relationship", _NS) if r.get("Id") == rid][0]
        target = target.lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sst.findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter("{%s}t" % _NS["m"])))
        ws = ET.fromstring(z.read(target))
    rows = []
    for row in ws.findall("m:sheetData/m:row", _NS):
        vals = {}
        for c in row.findall("m:c", _NS):
            ref = c.get("r")
            col = 0
            for ch in re.match(r"[A-Z]+", ref).group(0):
                col = col * 26 + ord(ch) - 64
            t = c.get("t")
            if t == "inlineStr":
                v = "".join(x.text or "" for x in c.iter("{%s}t" % _NS["m"]))
            else:
                ve = c.find("m:v", _NS)
                v = None if ve is None else ve.text
                if v is not None:
                    if t == "s":
                        v = shared[int(v)]
                    elif t in (None, "n"):
                        fv = float(v)
                        v = int(fv) if fv.is_integer() else fv
            vals[col - 1] = v
        if vals:
            rows.append([vals.get(i) for i in range(max(vals) + 1)])
        else:
            rows.append([])
    return rows


XLSX_HEADERS = ["br"] + ["B%d" % i for i in range(1, KK + 1)] + ["max_zajednickih", "susjedni"]


def read_combinations_xlsx(path):
    rows = read_xlsx(path, "kombinacije")
    if not rows:
        return []
    head = [str(h).strip() if h is not None else "" for h in rows[0]]
    try:
        idx = [head.index("B%d" % i) for i in range(1, KK + 1)]
    except ValueError:
        raise InputError("%s: list 'kombinacije' nema stupce B1-B%d" % (path, KK))
    out = []
    for r in rows[1:]:
        vals = [r[i] if i < len(r) else None for i in idx]
        if all(v is None or str(v).strip() == "" for v in vals):
            continue
        out.append(parse_combo_line(" ".join(str(v) for v in vals), "%s, redak %d" % (Path(path).name, len(out) + 2)))
    return out
