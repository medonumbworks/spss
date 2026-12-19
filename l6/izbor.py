#!/usr/bin/env python3
"""izbor.py - iz zadanih kombinacija (npr. dodatnih300/kombinacije.xlsx) izdvaja N kombinacija koje uz vec
uplacene (played.txt) daju najvece vjerojatnosti: leksikografski P(5+), zatim P(4+), zatim P(bilo koji dobitak).

Pokretanje:  python3 izbor.py --dir D --iz KANDIDATI.xlsx
Ulaz u D: config.py (N, CIJENA, BUDZET_EUR; BEZ_SUSJEDNIH i MAX_ZAJEDNICKIH vrijede kao ogranicenja izbora),
          played.txt (vec uplacene kombinacije), history.csv (neobavezno, samo informativni backtest).
Izlaz u D: kombinacije.xlsx, report.md.
Pretraga koristi numpy (tocni brojaci pokrivenosti za svih 8.145.060 glavnih izvlacenja); konacne brojke
racuna C evaluator (l6eval) i moraju se slagati s brojacima pretrage.
Izlazni kodovi: 0 gotovo; 2 treba upisati/ispraviti ulaz; 3 budzet premasen; 4 C evaluator ili numpy
                nedostupni; 5 test ili provjera nije prosla.
"""
import argparse
import secrets
import sys
import time
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import l6
import l6lib as L

KEYS, CRIT, Stop, say = l6.KEYS, l6.CRIT, l6.Stop, l6.say
SINGLE = {"any": 194_130 * L.NBON, "p4": 11_350 * L.NBON, "p5": 235 * L.NBON, "p51": 273, "p6": L.NBON}
RETRIES = 50                  # pokusaji slucajnog pocetka kad pravila zabranjuju neke parove


# ----------------------------------------------------------------------------- tocni skupovi izvlacenja
def build_space(np):
    """Tablice za nabrajanje izvlacenja s >= k pogodaka i colex rang (0 .. 8.145.059) izvlacenja."""
    def idx(n, k):
        lst = list(combinations(range(n), k))
        return np.array(lst, dtype=np.int64).reshape(len(lst), k)
    return {"np": np, "T": np.array([[comb(p, c) for c in range(L.KK + 1)] for p in range(L.NN)], dtype=np.int64),
            "idx6": {k: idx(L.KK, k) for k in range(L.KK + 1)},
            "idxc": {j: idx(L.NN - L.KK, j) for j in range(L.KK - 2)}}


def colex_rank(space, masks):
    """Rang izvlacenja (maske) u colex poretku: sum C(p_j, j) po pozicijama bitova p_1 < ... < p_6."""
    np, T = space["np"], space["T"]
    cnt = np.zeros(masks.shape, dtype=np.int64)
    rank = np.zeros(masks.shape, dtype=np.int64)
    one = np.uint64(1)
    for p in range(L.NN):
        bit = ((masks >> np.uint64(p)) & one).astype(np.int64)
        cnt += bit
        rank += bit * T[p][cnt]
    return rank.astype(np.int32)


def draw_ids(space, mask, kmin):
    """Rangovi svih glavnih izvlacenja s >= kmin pogodaka za kombinaciju (kmin >= 3)."""
    np = space["np"]
    t = L.from_mask(mask)
    c = [x for x in range(1, L.NN + 1) if x not in t]
    bt = np.array([1 << (x - 1) for x in t], dtype=np.uint64)
    bc = np.array([1 << (x - 1) for x in c], dtype=np.uint64)

    def ors(bits, ix):
        if ix.shape[1] == 0:
            return np.zeros(ix.shape[0], dtype=np.uint64)
        return np.bitwise_or.reduce(bits[ix], axis=1)
    parts = [(ors(bt, space["idx6"][k])[:, None] | ors(bc, space["idxc"][L.KK - k])[None, :]).ravel()
             for k in range(kmin, L.KK + 1)]
    return colex_rank(space, np.concatenate(parts))


# ----------------------------------------------------------------------------- pretraga
class State:
    """Odabrani podskup kandidata i brojaci pokrivenosti (>= 5, >= 4 i >= 3 pogotka) po izvlacenju."""

    def __init__(self, np, base, D, conf, allowed):
        self.np, self.D, self.conf, self.allowed = np, D, conf, allowed
        self.c = [b.copy() for b in base]                    # brojaci za 5+, 4+, 3+
        self.V = [int(np.count_nonzero(c)) for c in self.c]  # broj pokrivenih izvlacenja
        self.insel = np.zeros(len(D[0]), dtype=bool)
        self.nconf = np.zeros(len(D[0]), dtype=np.int32)

    def add(self, u):
        for lvl in range(3):
            ix = self.D[lvl][u]
            self.V[lvl] += int(self.np.count_nonzero(self.c[lvl][ix] == 0))
            self.c[lvl][ix] += 1
        self.insel[u] = True
        if self.conf is not None:
            self.nconf += self.conf[u]

    def remove(self, t):
        for lvl in range(3):
            ix = self.D[lvl][t]
            self.c[lvl][ix] -= 1
            self.V[lvl] -= int(self.np.count_nonzero(self.c[lvl][ix] == 0))
        self.insel[t] = False
        if self.conf is not None:
            self.nconf -= self.conf[t]

    def free(self):
        ok = self.allowed & ~self.insel
        if self.conf is not None:
            ok &= self.nconf == 0
        return self.np.flatnonzero(ok)

    def best(self, U, ref):
        """Leksikografski najbolji dodatak iz U prema stanju ref = (V5, V4, V3): (delta, kandidati s tom deltom)."""
        np, delta = self.np, []
        for lvl in range(3):
            if lvl < 2:
                g = np.count_nonzero(self.c[lvl][self.D[lvl][U]] == 0, axis=1)
            else:
                g = np.array([np.count_nonzero(self.c[2][self.D[2][u]] == 0) for u in U])
            d = g + self.V[lvl] - ref[lvl]
            m = int(d.max())
            delta.append(m)
            U = U[d == m]
        return tuple(delta), U

    def greedy(self, n, rng):
        """Svaki korak dodaje kandidata s najvecim dobitkom za 5+, zatim 4+, zatim 3+; jednaki: slucajno."""
        while int(self.insel.sum()) < n:
            U = self.free()
            if len(U) == 0:
                return False
            _, U = self.best(U, tuple(self.V))
            self.add(int(rng.choice(U)))
        return True

    def random_fill(self, n, rng):
        for u in rng.permutation(self.np.flatnonzero(self.allowed)):
            if int(self.insel.sum()) >= n:
                break
            if self.conf is None or self.nconf[u] == 0:
                self.add(int(u))
        return int(self.insel.sum()) >= n

    def local_search(self, rng):
        """Zamjene (izbaci t, ubaci u) dok postoji leksikografsko poboljsanje (5+, 4+, 3+). Vraca broj zamjena."""
        np, swaps = self.np, 0
        while True:
            improved = False
            for t in rng.permutation(np.flatnonzero(self.insel)):
                t = int(t)
                if not self.insel[t]:
                    continue
                ref = tuple(self.V)
                self.remove(t)
                U = self.free()
                U = U[U != t]
                if len(U):
                    delta, U = self.best(U, ref)
                    if delta > (0, 0, 0):
                        self.add(int(rng.choice(U)))
                        swaps += 1
                        improved = True
                        continue
                self.add(t)
            if not improved:
                return swaps


def prepare(space, cands, played):
    """Za kandidate: rangovi izvlacenja s >= 5, >= 4, >= 3 pogotka; za uplacene: brojaci pokrivenosti."""
    np = space["np"]
    D = [np.stack([draw_ids(space, m, k) for m in cands]) for k in (5, 4, 3)]
    base = [np.zeros(L.NDRAWS, dtype=np.int16) for _ in range(3)]
    for p in played:
        for lvl, k in enumerate((5, 4, 3)):
            base[lvl][draw_ids(space, p, k)] += 1
    return D, base


def search(space, cands, played, n, allowed, conf, seeds, prep=None):
    """len(seeds) pokretanja: prvo pohlepni pocetak, ostala slucajni; svako doradeno zamjenama.
    Vraca listu {"fail", "sel" (indeksi kandidata), "V5", "V4", "V3" (broj pokrivenih glavnih izvlacenja), "swaps",
    "start", "secs"}."""
    np = space["np"]
    D, base = prep or prepare(space, cands, played)
    out = []
    for r, seed in enumerate(seeds):
        t0 = time.time()
        rng = np.random.default_rng(seed)
        start = "pohlepni" if r == 0 else "slucajni"
        st = State(np, base, D, conf, allowed)
        if r == 0:
            ok = st.greedy(n, rng)
        else:
            ok = False
            for _ in range(RETRIES):
                st = State(np, base, D, conf, allowed)
                if st.random_fill(n, rng):
                    ok = True
                    break
        if not ok:
            out.append({"fail": True, "start": start, "secs": time.time() - t0})
            continue
        swaps = st.local_search(rng)
        out.append({"fail": False, "sel": sorted(int(i) for i in np.flatnonzero(st.insel)), "V5": st.V[0],
                    "V4": st.V[1], "V3": st.V[2], "swaps": swaps, "start": start, "secs": time.time() - t0})
    return out


# ----------------------------------------------------------------------------- izvjestaj
def build_report(ctx):
    cfg, n, m_pl, c_all = ctx["cfg"], ctx["N"], len(ctx["played"]), ctx["n_cands"]
    out = ["# Loto 6 – izbor %d od %d kombinacija za izvlačenje %s" % (
        n, c_all, L.DRAW_LABEL.replace("nedjelja", "u nedjelju")), ""]
    out.append("Generirano %s · ulog %s = %d × %s (cijena iz config.py, provjerite je na uplatnom mjestu) · budžet %s · "
               "kandidati: %s (%d) · već uplaćeno (played.txt): %d · BEZ_SUSJEDNIH = %s · MAX_ZAJEDNICKIH = %d"
               % (ctx["when"], L.fmt_eur(ctx["stake"]), n, L.fmt_eur(cfg["CIJENA"]), L.fmt_eur(cfg["BUDZET_EUR"]),
                  ctx["src"], c_all, m_pl, cfg["BEZ_SUSJEDNIH"], cfg["MAX_ZAJEDNICKIH"]))
    out.append("")
    out.append("Izabrane kombinacije (u zagradi redni broj među kandidatima):")
    out.append("")
    out.append("```text")
    cells = ["%3d) %s [%3d]" % (i + 1, L.fmt_combo(mk), ctx["src_no"][i]) for i, mk in enumerate(ctx["combos"])]
    for r in range(0, len(cells), 4):
        out.append("  ".join(cells[r:r + 4]))
    out.append("```")
    out.append("")
    head = ["Kriterij", "Uplaćene + izabranih %d (%d)" % (n, m_pl + n),
            "Uplaćene + %d slučajno izabranih od %d (prosjek 20)" % (n, c_all),
            "Uplaćene + %d novih slučajnih (prosjek 20)" % n, "Samo uplaćene (%d)" % m_pl,
            "Uplaćene + svih %d (%d)" % (c_all, m_pl + c_all), "Gornja granica (%d)" % (m_pl + n)]
    out.append("| " + " | ".join(head) + " |")
    out.append("|---|" + "---:|" * (len(head) - 1))
    cols = [ctx["chosen"], ctx["rand_sub"], ctx["rand_new"], ctx["played_st"], ctx["all_st"], ctx["bounds"]]
    for key, name in CRIT:
        if key == "p6":
            vals = [L.fmt_odds(c[key]) for c in cols]
        else:
            vals = [L.fmt_pct(Fraction(c[key], L.NOUT)) for c in cols]
        out.append("| " + " | ".join([name] + vals) + " |")
    out.append("")
    out.append("Napomene:")
    if ctx["fixed_top"]:
        out.append("- P(5+), P(5+1 ili bolje) i P(6) jednaki su za svaki izbor %d od ovih %d (nijedan par u portfelju "
                   "ne dijeli više od 3 broja; P(6) = %d/8.145.060), pa izbor stvarno odlučuju P(4+), zatim "
                   "P(bilo koji)." % (n, c_all, m_pl + n))
    sp = ctx["spread"]
    out.append("- Postupak: točni brojači pokrivenosti za svih 8.145.060 izvlačenja; %d pokretanja (pohlepni početak + "
               "slučajni počeci, seedovi iz secrets), svako dorađeno zamjenama (izbaci jednu, ubaci jednu) dok ima "
               "poboljšanja; među jednako dobrima (razlika < 0,0001 pp) bira secrets (jednako dobrih: %d). P(4+) po "
               "pokretanjima: %s – %s." % (ctx["runs"], ctx["ties"], L.fmt_pct(sp[0]), L.fmt_pct(sp[1])))
    out.append("- Sve brojke u tablici računa C evaluator točno (svih %s ishoda); brojači pretrage slažu se s njim u "
               "svakom pokretanju." % L.fmt_int(L.NOUT))
    out.append("- Sve kombinacije pojedinačno su jednako vjerojatne, a očekivani povrat po euru isti je za svaki izbor; "
               "izbor mijenja samo to koliko se kombinacije međusobno i s uplaćenima preklapaju.")
    bt = ctx["backtest"]
    if bt:
        out.append("- Backtest (history.csv, izvlačenja: %d; samo informativno): portfelj (uplaćene + izabrane) bi imao "
                   "dobitak u %d, 4+ u %d, 5+ u %d izvlačenja; uplaćene + slučajno izabrane (prosjek 20): %s / %s / %s. "
                   "Prošla izvlačenja ne predviđaju buduća i nisu utjecala na izbor." % (
                       bt["draws"], bt["chosen"]["any"], bt["chosen"]["p4"], bt["chosen"]["p5"],
                       L._fmt_dec(bt["rand"]["any"], 1), L._fmt_dec(bt["rand"]["p4"], 1),
                       L._fmt_dec(bt["rand"]["p5"], 1)))
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- glavni tok
def rel(path, base):
    try:
        return path.relative_to(base)
    except ValueError:
        return path


def run(d, src):
    t_start = time.time()
    cfg_path = d / "config.py"
    try:
        cfg, missing = L.load_config(cfg_path)
    except L.InputError as e:
        raise Stop(2, "NIJE POKRENUTO: greska u config.py: %s. Nista nije izabrano." % e)
    if missing:
        raise Stop(2, "NIJE POKRENUTO: u %s nisu upisani %s (N = broj kombinacija za izbor, CIJENA, BUDZET_EUR). "
                      "Nista nije izabrano." % (cfg_path, ", ".join(missing)))
    n = cfg["N"]
    stake = Decimal(n) * cfg["CIJENA"]
    if stake > cfg["BUDZET_EUR"]:
        raise Stop(3, "NIJE POKRENUTO: budzet premasen: N * CIJENA = %d * %s = %s > BUDZET_EUR = %s. "
                      "Nista nije izabrano. Uskladite N i BUDZET_EUR u config.py."
                   % (n, L.fmt_eur(cfg["CIJENA"]), L.fmt_eur(stake), L.fmt_eur(cfg["BUDZET_EUR"])))
    say("Izbor za Loto 6, izvlacenje %s: N = %d, ulog %d * %s = %s <= budzet %s." % (
        L.DRAW_LABEL, n, n, L.fmt_eur(cfg["CIJENA"]), L.fmt_eur(stake), L.fmt_eur(cfg["BUDZET_EUR"])))
    nosusj, maxc = cfg["BEZ_SUSJEDNIH"], cfg["MAX_ZAJEDNICKIH"]
    try:
        cands_all = L.read_combinations_xlsx(src)
        pl = d / "played.txt"
        played = list(dict.fromkeys(L.load_played(pl))) if pl.exists() else []
    except (L.InputError, OSError, KeyError, ValueError) as e:
        raise Stop(2, "NIJE POKRENUTO: %s. Nista nije izabrano." % e)
    if not cands_all:
        raise Stop(2, "NIJE POKRENUTO: %s nema kombinacija. Nista nije izabrano." % src)
    seen, cands, src_no, dropped = set(), [], [], {"dupl": 0, "played": 0, "susj": 0, "maxc": 0}
    played_set = set(played)
    for i, m in enumerate(cands_all):
        if m in seen:
            dropped["dupl"] += 1
            continue
        seen.add(m)
        if m in played_set:
            dropped["played"] += 1
        elif nosusj and L.has_consecutive(m):
            dropped["susj"] += 1
        elif any(L.popcount(m & p) > maxc for p in played):
            dropped["maxc"] += 1
        else:
            cands.append(m)
            src_no.append(i + 1)
    say("Kandidati (%s): %d; uplacene (played.txt): %d; za izbor ostaje %d%s." % (
        src, len(cands_all), len(played), len(cands),
        "" if not any(dropped.values()) else " (izbaceno: %s)" % ", ".join(
            "%s %d" % (k, v) for k, v in dropped.items() if v)))
    if n > len(cands):
        raise Stop(2, "NIJE POKRENUTO: N = %d, a za izbor je dostupno samo %d kombinacija. Nista nije izabrano."
                   % (n, len(cands)))
    history = None
    hp = d / "history.csv"
    if hp.exists():
        history, skipped = L.load_history(hp)
        say("history.csv: %d izvlacenja (samo informativni backtest)." % len(history))
    try:
        import numpy as np
    except ImportError:
        raise Stop(4, "NIJE POKRENUTO: izbor treba numpy (pip install numpy). Nista nije izabrano ni prikazano kao "
                      "optimizirano.")
    try:
        binary = L.ensure_binary()
    except L.EvalError as e:
        raise Stop(4, "NIJE POKRENUTO: C evaluator se ne moze prevesti ili pokrenuti (%s). Nista nije izabrano." % e)

    # ---------------- Faza 1: evaluator i nabrajanje izvlacenja moraju se tocno slagati
    ok, lines, single, _ = l6.phase1(binary)
    for ln in lines:
        say(ln)
    space = build_space(np)
    t1 = L.to_mask(l6.TEST_COMBO)
    i4, i3 = draw_ids(space, t1, 4), draw_ids(space, t1, 3)
    first = int(colex_rank(space, np.array([L.to_mask(range(1, 7))], dtype=np.uint64))[0])
    last = int(colex_rank(space, np.array([L.to_mask(range(40, 46))], dtype=np.uint64))[0])
    nab_ok = (len(i4) == len(np.unique(i4)) == single["p4"] // L.NBON and
              len(i3) == len(np.unique(i3)) == single["any"] // L.NBON and first == 0 and last == L.NDRAWS - 1)
    say("  nabrajanje izvlacenja (colex rang 0..8.145.059; 4+ = %s, 3+ = %s izvlacenja za %s): %s" % (
        L.fmt_int(len(i4)), L.fmt_int(len(i3)), " ".join(map(str, l6.TEST_COMBO)), "OK" if nab_ok else "NE"))
    if not (ok and nab_ok):
        raise Stop(5, "GRESKA: evaluator ili nabrajanje izvlacenja ne reproducira ocekivane brojeve. Nista nije izabrano.")

    # ---------------- pretraga
    allowed = np.ones(len(cands), dtype=bool)
    conf = None
    if maxc < L.KK - 1:
        cm = np.array([[i != j and L.popcount(a & b) > maxc for j, b in enumerate(cands)] for i, a in enumerate(cands)])
        conf = cm.astype(np.int32) if cm.any() else None
    say("Pretraga: %d pokretanja, izbor %d od %d (leksikografski 5+ -> 4+ -> bilo koji)..." % (L.SA_RUNS, n, len(cands)))
    t0 = time.time()
    prep = prepare(space, cands, played)
    runs = search(space, cands, played, n, allowed, conf, [L.new_seed() for _ in range(L.SA_RUNS)], prep=prep)
    valid = [r for r in runs if not r["fail"]]
    say("  %d valjanih pokretanja od %d, %.1f s (zamjena po pokretanju: %s)" % (
        len(valid), len(runs), time.time() - t0, ", ".join(str(r["swaps"]) for r in valid)))
    if len(valid) < L.SA_RUNS:
        raise Stop(5, "NIJE POKRENUTO DO KRAJA: samo %d od %d pokretanja nasla je izbor koji zadovoljava pravila. "
                      "Nista nije prikazano kao optimizirano." % (len(valid), len(runs)))
    for r in valid:
        sel = [cands[i] for i in r["sel"]]
        v = L.rule_violations(sel, played, nosusj, maxc)
        if v or len(set(r["sel"])) != n:
            raise Stop(5, "GRESKA: izbor krsi pravila: %s" % v[:3])

    # ---------------- tocna evaluacija i izbor
    ev = L.eval_sets(binary, [played + [cands[i] for i in r["sel"]] for r in valid], detail=False)
    for r, e in zip(valid, ev):
        if (e["p5"], e["p4"], e["any"]) != tuple(L.NBON * r[k] for k in ("V5", "V4", "V3")):
            raise Stop(5, "GRESKA: brojaci pretrage (5+ %d, 4+ %d, 3+ %d izvlacenja) ne slazu se s C evaluatorom "
                          "(%d, %d, %d)." % (r["V5"], r["V4"], r["V3"], e["p5"] // L.NBON, e["p4"] // L.NBON,
                                             e["any"] // L.NBON))
    (chosen_st, chosen_run), ties = L.lexi_select(list(zip(ev, valid)))
    say("  brojaci pretrage = C evaluator u svih %d pokretanja: OK; izabrano medu %d jednako dobrih (secrets)."
        % (len(valid), ties))
    sel_idx = chosen_run["sel"]
    chosen_set = [cands[i] for i in sel_idx]
    m_all = len(played) + n
    bounds = {k: min(L.NOUT, m_all * SINGLE[k]) for k in KEYS}
    rng = secrets.SystemRandom()
    rsub = [rng.sample(range(len(cands)), n) for _ in range(20)]
    rnew = [L.random_set(n, played + cands) for _ in range(20)]
    ev2 = L.eval_sets(binary, [played + [cands[i] for i in s] for s in rsub] + [played + s for s in rnew]
                      + [played + cands] + ([played] if played else []), detail=False)
    rand_sub = {k: Fraction(sum(e[k] for e in ev2[:20]), 20) for k in KEYS}
    rand_new = {k: Fraction(sum(e[k] for e in ev2[20:40]), 20) for k in KEYS}
    all_st = ev2[40]
    played_st = ev2[41] if played else {k: 0 for k in KEYS}
    errors = []
    for k, name in CRIT:
        if chosen_st[k] > bounds[k]:
            errors.append("%s iznad gornje granice" % name)
        if chosen_st[k] < rand_sub[k]:
            errors.append("%s ispod prosjeka slucajno izabranih" % name)
        if chosen_st[k] > all_st[k] or chosen_st[k] < played_st[k]:
            errors.append("%s izvan [samo uplacene, svi kandidati]" % name)
    if chosen_st["p6"] != L.NBON * m_all:
        errors.append("cinjenica 2: P(6) != (N+M)/8.145.060")
    maxc_all = max(L.max_common(cands, played) + L.max_common(played, []) + [0])
    fixed_top = maxc_all <= 3
    if fixed_top and (chosen_st["p5"] != bounds["p5"] or chosen_st["p51"] != bounds["p51"]
                      or rand_sub["p5"] != bounds["p5"]):
        errors.append("cinjenica 4: 5+ / 5+1 nije na granici iako nijedan par ne dijeli vise od 3 broja")
    if errors:
        raise Stop(5, "GRESKA u provjerama: " + "; ".join(errors))
    say("  sve vrijednosti <= gornje granice, >= prosjeka slucajno izabranih i unutar [samo uplacene, svi kandidati].")

    bt = None
    if history:
        bt = {"draws": len(history), "chosen": l6.backtest(history, played + chosen_set, None)}
        rb = [l6.backtest(history, played + [cands[i] for i in s], None) for s in rsub]
        bt["rand"] = {k: Fraction(sum(r[k] for r in rb), 20) for k in ("any", "p4", "p5")}

    # ---------------- izlaz
    order = sorted(range(n), key=lambda i: L.from_mask(chosen_set[i]))
    combos = [chosen_set[i] for i in order]
    numbers = [src_no[sel_idx[i]] for i in order]
    mcs = L.max_common(combos, played)
    rows = [[i + 1] + L.from_mask(m) + [mcs[i], "DA" if L.has_consecutive(m) else "NE"] for i, m in enumerate(combos)]
    L.write_xlsx(d / "kombinacije.xlsx", "kombinacije", L.XLSX_HEADERS, rows)
    p4s = [Fraction(e["p4"], L.NOUT) for e in ev]
    ctx = {"cfg": cfg, "N": n, "played": played, "n_cands": len(cands), "src": rel(src, d.parent), "stake": stake,
           "when": datetime.now().strftime("%d.%m.%Y. %H:%M"),
           "combos": combos, "src_no": numbers, "chosen": chosen_st, "rand_sub": rand_sub, "rand_new": rand_new,
           "played_st": played_st, "all_st": all_st, "bounds": bounds, "fixed_top": fixed_top, "runs": len(valid),
           "ties": ties, "spread": (min(p4s), max(p4s)), "backtest": bt}
    (d / "report.md").write_text(build_report(ctx), encoding="utf-8")

    say("")
    say("SAZETAK (tocno, od %s ishoda; portfelj = uplacene %d + izabrane %d):" % (L.fmt_int(L.NOUT), len(played), n))
    for k, name in CRIT:
        f = L.fmt_odds if k == "p6" else (lambda c: L.fmt_pct(Fraction(c, L.NOUT)))
        say("  %-22s izbor %s | slucajno izabrane %s | nove slucajne %s | samo uplacene %s | svi kandidati %s | "
            "granica %s" % (name, f(chosen_st[k]), f(rand_sub[k]), f(rand_new[k]), f(played_st[k]), f(all_st[k]),
                            f(bounds[k])))
    say("  P(4+) po pokretanjima: %s - %s; ukupno %.1f s" % (L.fmt_pct(min(p4s)), L.fmt_pct(max(p4s)),
                                                           time.time() - t_start))
    say("Zapisano: %s, %s" % (d / "kombinacije.xlsx", d / "report.md"))
    return 0


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description="Loto 6: izbor N kombinacija iz zadanih, uz uplacene (played.txt)")
    ap.add_argument("--dir", required=True, help="direktorij s config.py, played.txt; izlaz kombinacije.xlsx, report.md")
    ap.add_argument("--iz", required=True, help="xlsx s kandidatima (list 'kombinacije', stupci B1-B6)")
    args = ap.parse_args(argv)
    d = Path(args.dir).resolve()
    src = Path(args.iz).resolve()
    try:
        return run(d, src)
    except Stop as e:
        say(e.msg)
        stale = [x for x in ("kombinacije.xlsx", "report.md") if (d / x).exists()]
        if stale and e.code != 0:
            say("Napomena: postojeci %s potjecu iz ranijeg pokretanja i nisu azurirani." % ", ".join(stale))
        return e.code
    except L.EvalError as e:
        say("NIJE POKRENUTO DO KRAJA: %s. Nista nije prikazano kao optimizirano." % e)
        return 4


if __name__ == "__main__":
    sys.exit(main())
