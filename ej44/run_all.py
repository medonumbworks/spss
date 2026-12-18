#!/usr/bin/env python3
"""FAZA 4 + FAZA 5: sve varijante, egzaktna provjera, izbor, tie-break, usporedbe.

Koraci (sve slučajno iz modula `secrets`):
  1. po POKRETANJA_PO_VARIJANTI početnih skupova (FAZA 3) i sjemena za svaku varijantu,
  2. anneal.c: A (max P(bilo kakav)), A_slobodno (bez ograde raspršenosti), C (max P(I-VII)),
     zatim B (max P(povrat) uz P(bilo kakav) >= 75 %), zatim D (ponderirani zbroj normiran
     najboljim vrijednostima A/B/C),
  3. SVAKI kandidat egzaktno preko svih 139.838.160 izvlačenja (evaluator.c),
  4. leksikografski izbor s tolerancijom 0,0001 pp, tvrda granica P(bilo kakav) >= 75 %,
  5. tie-break preimenovanjem brojeva (vjerojatnosti nepromijenjene, provjereno egzaktno),
  6. 20 slučajnih skupova, gornje granice, provjere, trošak ograda.
Izlaz: results/summary.json, sets/{A,B,C,D,A_slobodno}.txt
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import time
from fractions import Fraction

import ej44common as C
import init_set

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SETS = os.path.join(HERE, "sets")
WORK = os.path.join(RES, "work")
ANNEAL = os.path.join(HERE, "anneal")
RNG = secrets.SystemRandom()
T = C.TOTAL_DRAWS
TOL = Fraction(1, 10**6)            # 0,0001 postotnog boda
THREADS = int(os.environ.get("EJ44_THREADS", os.cpu_count() or 4))

CFG = C.load_config()
N = CFG["N"]
RUNS = max(20, CFG["POKRETANJA_PO_VARIJANTI"])
AMIN = Fraction(str(CFG["CILJ_MIN_BILO_KAKAV_DOBITAK"]))
PRIZES = C.load_prizes()
PRIZES_C = C.prizes_cents(PRIZES)
THR_C = C.eur_to_cents(CFG["ulog"])
PLAYED = C.load_played()
PLAYED_PATH = os.path.join(HERE, "played.txt")

# parametri pretrage (uzorak samo tijekom pretrage; sve konačne brojke egzaktne)
SA_FAST = dict(M=60000, moves=30000)
SA_RET = dict(M=30000, moves=10000)
AMIN_SA = float(AMIN) + 0.0035      # sigurnosna margina zbog uzorka; konačno se provjerava egzaktno


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def make_inits(tag, k):
    paths = []
    for i in range(k):
        p = os.path.join(WORK, f"init_{tag}_{i:02d}.txt")
        rows = init_set.make_init_set(N, PLAYED)
        C.write_rows(p, rows, header="FAZA 3 početni skup (secrets)")
        paths.append(p)
    return paths


def job_line(d):
    return " ".join(f"{k}={v}" for k, v in d.items())


def run_jobs(name, jobs):
    jf = os.path.join(WORK, f"jobs_{name}.txt")
    with open(jf, "w") as f:
        for j in jobs:
            f.write(job_line(j) + "\n")
    cmd = [ANNEAL, "--jobs", jf, "--threads", str(THREADS),
           "--prizes", ",".join(map(str, PRIZES_C)), "--threshold", str(THR_C)]
    if os.path.exists(PLAYED_PATH):
        cmd += ["--played", PLAYED_PATH]
    t0 = time.time()
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    res = [json.loads(l) for l in out.splitlines() if l.strip().startswith("{")]
    with open(os.path.join(WORK, f"log_{name}.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    log(f"{name}: {len(res)} pokretanja, {time.time() - t0:.0f} s")
    if len(res) != len(jobs):
        raise RuntimeError(f"{name}: očekivano {len(jobs)} rezultata, dobiveno {len(res)}")
    return res


def exact(rows_or_path):
    r = C.run_evaluator(rows_or_path, PRIZES_C, THR_C)
    return {
        "any": r["any_pass1"], "ret": r["ret"], "hi": r["hi_I_VII"], "iv": r["iv_or_better"],
        "jackpot": r["jackpot_I"], "ret_sure_I_III": r["ret_sure_I_III"],
        "ret_by_amount_only": r["ret_by_amount_only"], "class_presence": r["class_presence"],
        "prize_sum_cents": r["prize_sum_cents"], "maxge": r.get("main_draws_max_hits_ge"),
    }


def disp_summary(rows):
    d = C.dispersion(rows)
    return {k: v for k, v in d.items()}


def candidate(variant, sa, rows=None):
    path = sa["out"]
    rows = rows or C.read_rows(path)
    ex = exact(path)
    errs = C.validate_rows(rows, PLAYED, N)
    c = {"variant": variant, "seed": sa.get("seed"), "init": sa.get("init"), "out": path,
         "sa": {k: sa.get(k) for k in ("f", "wins", "M", "iters", "proposed", "accepted", "T0", "T1",
                                       "seconds", "nhot", "cceil", "ok", "why")},
         "valid": not errs, "errors": errs, "dispersion_ok": C.dispersion_ok(rows),
         "rows": [[list(m), list(e)] for m, e in (C.normalize_row(r) for r in rows)]}
    c.update(ex)
    return c


def frac(c, k):
    return Fraction(c[k], T)


def select(cands, order, need_amin=True, need_disp=True):
    pool = [c for c in cands if c["valid"] and (not need_disp or c["dispersion_ok"])
            and (not need_amin or frac(c, "any") >= AMIN)]
    if not pool:
        return None
    for k in order:
        val = (lambda c: c[k]) if k == "score" else (lambda c: frac(c, k))
        m = max(val(c) for c in pool)
        pool = [c for c in pool if val(c) >= m - TOL]
    return RNG.choice(pool)       # preostali izjednačeni (< 0,0001 pp): slučajno iz secrets


# ------------------------------------------------------------------------------------------
# tie-break: preimenovanje brojeva (permutacija oznaka ne mijenja nijednu vjerojatnost)
def _row_pattern(ms, es):
    s = sum(1 for a, b in zip(ms, ms[1:]) if b - a == 1)
    st = set(ms)
    for i in range(5):
        for j in range(i + 1, 5):
            if 2 * ms[j] - ms[i] in st:
                s += 1
    if es[1] - es[0] == 1:
        s += 1
    return s


def pattern_score(rows):
    return sum(_row_pattern(sorted(m), sorted(e)) for m, e in rows)


def low_share(rows):
    tot = sum(len(m) for m, _ in rows)
    return Fraction(sum(1 for m, _ in rows for x in m if x <= 31), tot)


def relabel(rows, iters=6000):
    um, ue = C.usage(rows)
    nums = list(range(1, 51))
    RNG.shuffle(nums)
    nums.sort(key=lambda x: -um[x])                 # najkorišteniji brojevi -> 32..50
    hi_lab = list(range(32, 51)); lo_lab = list(range(1, 32))
    RNG.shuffle(hi_lab); RNG.shuffle(lo_lab)
    mmap = {x: l for x, l in zip(nums, hi_lab + lo_lab)}
    eln = list(range(1, 13)); RNG.shuffle(eln)
    emap = {x: l for x, l in zip(range(1, 13), eln)}

    def apply(mm, em):
        return [(tuple(sorted(mm[x] for x in m)), tuple(sorted(em[x] for x in e))) for m, e in rows]

    cur = apply(mmap, emap)
    best_s = pattern_score(cur)
    inv_use = {mmap[x]: um[x] for x in range(1, 51)}
    for _ in range(iters):
        if RNG.random() < 0.8:
            a, b = RNG.sample(range(1, 51), 2)       # oznake a, b
            same_grp = (a >= 32) == (b >= 32)
            if not same_grp and inv_use[a] != inv_use[b]:
                continue                             # ne smije povećati udio 1..31
            xa = next(x for x in mmap if mmap[x] == a); xb = next(x for x in mmap if mmap[x] == b)
            mmap[xa], mmap[xb] = b, a
            new = apply(mmap, emap); s = pattern_score(new)
            if s <= best_s:
                best_s, cur = s, new
                inv_use[a], inv_use[b] = inv_use[b], inv_use[a]
            else:
                mmap[xa], mmap[xb] = a, b
        else:
            a, b = RNG.sample(range(1, 13), 2)
            emap[a], emap[b] = emap[b], emap[a]
            new = apply(mmap, emap); s = pattern_score(new)
            if s <= best_s:
                best_s, cur = s, new
            else:
                emap[a], emap[b] = emap[b], emap[a]
    return cur


def finalize(name, c):
    """Tie-break preimenovanjem + egzaktna provjera da su sve brojke iste."""
    rows0 = [(tuple(m), tuple(e)) for m, e in c["rows"]]
    for attempt in range(20):
        rows1 = relabel(rows0)
        if not C.validate_rows(rows1, PLAYED, N):
            break
    else:
        rows1 = rows0
    path = os.path.join(SETS, f"{name}.txt")
    C.write_rows(path, rows1, header=f"ej44 varijanta {name} (egzaktno vrednovano; vidi report.md)")
    ex = exact(path)
    same = all(ex[k] == c[k] for k in ("any", "ret", "hi", "iv", "jackpot", "class_presence", "prize_sum_cents"))
    out = dict(c)
    out.update({"final_path": path, "relabel_identical": same,
                "pattern_before": pattern_score(rows0), "pattern_after": pattern_score(rows1),
                "low_share_before": float(low_share(rows0)), "low_share_after": float(low_share(rows1)),
                "rows_before_relabel": c["rows"],
                "rows": [[list(m), list(e)] for m, e in rows1], "dispersion": disp_summary(rows1)})
    if not same:
        log(f"GREŠKA: preimenovanje {name} promijenilo vjerojatnosti -> zadržavam izvorni skup")
        C.write_rows(path, rows0, header=f"ej44 varijanta {name}")
        out["rows"] = c["rows"]
        out["dispersion"] = disp_summary(rows0)
    return out


# ------------------------------------------------------------------------------------------
def random_set():
    while True:
        rows = set()
        while len(rows) < N:
            rows.add((tuple(sorted(RNG.sample(range(1, 51), 5))), tuple(sorted(RNG.sample(range(1, 13), 2)))))
        rows = sorted(rows)
        if not C.validate_rows(rows, PLAYED, N):
            return rows


def bounds():
    ca = C.cells_single
    any1 = sum(ca(k) for k in C.CLASSES)
    hi1 = sum(ca(k) for k in C.CLASSES[:7])
    iv1 = sum(ca(k) for k in C.CLASSES[:4])
    y = 0                                     # E[min(dobitak retka, ulog)], I-III = ulog
    for i, k in enumerate(C.CLASSES):
        y += ca(k) * (THR_C if i < 3 else min(PRIZES_C[i], THR_C))
    return {
        "any": min(Fraction(1), Fraction(N * any1, T)),
        "hi": min(Fraction(1), Fraction(N * hi1, T)),
        "iv": min(Fraction(1), Fraction(N * iv1, T)),
        "jackpot": Fraction(N, T),
        "ret": min(Fraction(1), Fraction(N * y, T * THR_C)),     # Markov: P(sum min(x_i,ulog) >= ulog)
    }


def main():
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(SETS, exist_ok=True)
    t_start = time.time()
    seed = lambda: secrets.randbits(62)
    log(f"N={N}, pokretanja po varijanti={RUNS}, dretve={THREADS}, prag povrata={THR_C / 100:.2f} EUR")

    # ---- 1. A, A_slobodno, C ----
    jobs, tags = [], []
    for tag, extra in (("A", dict(balanced=1, wa=1)),
                       ("A_slobodno", dict(balanced=0, wa=1)),
                       ("C", dict(balanced=1, wa=1e-6, wh=1, thi=1, tret=0, T0=7e-10,
                                  amin=AMIN_SA, lam=10))):
        for p in make_inits(tag, RUNS):
            out = os.path.join(WORK, f"{tag}_{len([t for t in tags if t == tag]):02d}.txt")
            jobs.append(dict(mode="sa", init=p, out=out, seed=seed(), **SA_FAST, **extra))
            tags.append(tag)
    res1 = run_jobs("stage1", jobs)
    cands = {"A": [], "A_slobodno": [], "C": [], "B": [], "D": []}
    for r in res1:
        tag = os.path.basename(r["out"]).rsplit("_", 1)[0]
        cands[tag].append(candidate(tag, r))
    log("stage1 egzaktno vrednovan")
    best = {}
    best["A"] = select(cands["A"], ["any", "ret", "hi"])
    best["A_slobodno"] = select(cands["A_slobodno"], ["any", "ret", "hi"], need_disp=False)
    best["C"] = select(cands["C"], ["hi", "any", "ret"])

    # ---- 2. B ----
    jobs = []
    for i, p in enumerate(make_inits("B", RUNS)):
        jobs.append(dict(mode="sa", init=p, out=os.path.join(WORK, f"B_{i:02d}.txt"), seed=seed(), balanced=1,
                         **SA_RET, wa=1e-5, wr=1, wh=0, tret=1, thi=0, amin=AMIN_SA, lam=10))
    for r in run_jobs("stageB", jobs):
        cands["B"].append(candidate("B", r))
    best["B"] = select(cands["B"], ["ret", "any", "hi"])

    # ---- 3. D: 0,6*P_any/A* + 0,3*P_ret/B* + 0,1*P_hi/C* ----
    norm = {"any": frac(best["A"], "any"), "ret": frac(best["B"], "ret"), "hi": frac(best["C"], "hi")}
    W = {"any": Fraction(6, 10), "ret": Fraction(3, 10), "hi": Fraction(1, 10)}
    wa, wr, wh = (float(W[k] / norm[k]) for k in ("any", "ret", "hi"))
    jobs = []
    for i, p in enumerate(make_inits("D", RUNS)):
        jobs.append(dict(mode="sa", init=p, out=os.path.join(WORK, f"D_{i:02d}.txt"), seed=seed(), balanced=1,
                         **SA_RET, wa=f"{wa:.9g}", wr=f"{wr:.9g}", wh=f"{wh:.9g}", tret=1, thi=1,
                         amin=AMIN_SA, lam=10))
    for r in run_jobs("stageD", jobs):
        cands["D"].append(candidate("D", r))

    return conclude(cands, time.time() - (time.time() - t_start), [wa, wr, wh])


def conclude(cands, t_start, dweights):
    wa, wr, wh = dweights
    best = {}
    best["A"] = select(cands["A"], ["any", "ret", "hi"])
    best["A_slobodno"] = select(cands["A_slobodno"], ["any", "ret", "hi"], need_disp=False)
    best["C"] = select(cands["C"], ["hi", "any", "ret"])
    best["B"] = select(cands["B"], ["ret", "any", "hi"])
    norm = {"any": frac(best["A"], "any"), "ret": frac(best["B"], "ret"), "hi": frac(best["C"], "hi")}
    W = {"any": Fraction(6, 10), "ret": Fraction(3, 10), "hi": Fraction(1, 10)}

    def score(c):
        return sum(W[k] * frac(c, k) / norm[k] for k in W)

    for lst in cands.values():
        for c in lst:
            c["score"] = score(c)
    # D = argmax ocjene među SVIM egzaktno vrednovanim kandidatima s ogradom (ne samo D-pokretanjima)
    best["D"] = select([c for v in ("A", "B", "C", "D") for c in cands[v]], ["score", "any", "ret"])

    # ---- 4. tie-break + egzaktna provjera ----
    final = {}
    for name in ("A", "B", "C", "D", "A_slobodno"):
        if best[name] is None:
            log(f"GREŠKA: varijanta {name} nema valjanog kandidata")
            continue
        same_as = next((x for x in ("A", "B", "C") if name == "D" and x in final and best[x] is best["D"]), None)
        if same_as:
            final[name] = dict(final[same_as])
            C.write_rows(os.path.join(SETS, "D.txt"), [(tuple(m), tuple(e)) for m, e in final[name]["rows"]],
                         header=f"ej44 varijanta D (isti skup kao {same_as}; egzaktno vrednovano)")
            final[name]["final_path"] = os.path.join(SETS, "D.txt")
        else:
            final[name] = finalize(name, best[name])
        final[name]["source_variant"] = best[name]["variant"]
        final[name]["score"] = score(final[name])
        log(f"{name}: any {float(frac(final[name], 'any')):.6%} ret {float(frac(final[name], 'ret')):.6%} "
            f"hi {float(frac(final[name], 'hi')):.6%} relabel_identical={final[name]['relabel_identical']}")

    # ---- 5. slučajni skupovi, granice, provjere, trošak ograda ----
    rnd = [exact(random_set()) for _ in range(20)]
    rnd_avg = {k: sum(Fraction(r[k], T) for r in rnd) / len(rnd) for k in ("any", "ret", "hi", "iv", "jackpot")}
    rnd_min = {k: min(Fraction(r[k], T) for r in rnd) for k in ("any", "ret", "hi", "iv")}
    rnd_max = {k: max(Fraction(r[k], T) for r in rnd) for k in ("any", "ret", "hi", "iv")}
    rnd_avg["score"] = sum(sum(W[k] * Fraction(r[k], T) / norm[k] for k in W) for r in rnd) / len(rnd)
    B_ = bounds()
    checks = []
    for name, c in final.items():
        for k in ("any", "ret", "hi", "iv", "jackpot"):
            checks.append({"check": f"{name}: {k} <= gornja granica", "ok": frac(c, k) <= B_[k],
                           "value": float(frac(c, k)), "bound": float(B_[k])})
        checks.append({"check": f"{name}: jackpot = {N}/{T}", "ok": c["jackpot"] == N, "value": c["jackpot"]})
        ev1 = sum(C.cells_single(k) * PRIZES_C[i] for i, k in enumerate(C.CLASSES))
        checks.append({"check": f"{name}: zbroj dobitaka = {N} x po retku (E[povrat] neovisan o metodi)",
                       "ok": c["prize_sum_cents"] == N * ev1, "value": c["prize_sum_cents"]})
        checks.append({"check": f"{name}: valjan (FAZA 2)", "ok": c["valid"], "value": c["errors"]})
        checks.append({"check": f"{name}: preimenovanje ne mijenja vjerojatnosti", "ok": c["relabel_identical"]})
        if name != "A_slobodno":
            checks.append({"check": f"{name}: ograda raspršenosti", "ok": C.dispersion_ok(
                [(tuple(m), tuple(e)) for m, e in c["rows"]])})
            checks.append({"check": f"{name}: P(bilo kakav) >= {float(AMIN):.0%}", "ok": frac(c, "any") >= AMIN,
                           "value": float(frac(c, "any"))})
    prim = {"A": "any", "B": "ret", "C": "hi", "D": "score"}
    for name, k in prim.items():
        if name in final:
            v = final[name][k] if k == "score" else frac(final[name], k)
            checks.append({"check": f"{name}: ciljna mjera ({k}) >= prosjek 20 slučajnih", "ok": v >= rnd_avg[k],
                           "value": float(v), "random_avg": float(rnd_avg[k])})
    costs = {}
    if "A" in final and "A_slobodno" in final:
        costs["A"] = float(frac(final["A_slobodno"], "any") - frac(final["A"], "any")) * 100
    if "C" in final:
        at_bound = Fraction(final["C"]["hi"], T) == B_["hi"]
        costs["C"] = 0.0 if at_bound else None
        costs["C_note"] = ("C doseže apsolutnu gornju granicu P(I-VII) = 44 x P po retku, pa ograda ne košta ništa"
                           if at_bound else "C ne doseže gornju granicu")

    def F(x):
        return {"num": x.numerator, "den": x.denominator, "float": float(x)} if isinstance(x, Fraction) else x

    summary = {
        "config": CFG, "prizes_eur": {k: str(v) for k, v in PRIZES.items()}, "threshold_cents": THR_C,
        "played": [[list(m), list(e)] for m, e in PLAYED], "runs_per_variant": RUNS, "threads": THREADS,
        "sa_params": {"fast": SA_FAST, "ret": SA_RET, "amin_sa": AMIN_SA, "D_weights": [wa, wr, wh]},
        "total_draws": T, "norm": {k: F(v) for k, v in norm.items()},
        "final": {k: {kk: (F(vv) if isinstance(vv, Fraction) else vv) for kk, vv in v.items()} for k, v in final.items()},
        "candidates": {k: [{kk: (F(vv) if isinstance(vv, Fraction) else vv) for kk, vv in c.items() if kk != "rows"}
                           for c in v] for k, v in cands.items()},
        "random": {"avg": {k: F(v) for k, v in rnd_avg.items()}, "min": {k: F(v) for k, v in rnd_min.items()},
                   "max": {k: F(v) for k, v in rnd_max.items()}, "sets": rnd},
        "bounds": {k: F(v) for k, v in B_.items()}, "checks": checks, "costs_pp": costs,
        "seconds": time.time() - t_start, "D_source_variant": best["D"]["variant"] if best.get("D") else None,
    }
    with open(os.path.join(RES, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    bad = [c for c in checks if not c["ok"]]
    log(f"gotovo za {time.time() - t_start:.0f} s; provjere: {len(checks) - len(bad)}/{len(checks)} OK")
    for c in bad:
        log(f"GREŠKA provjere: {c}")
    return 0 if not bad else 2


def conclude_only():
    """Ponovi samo izbor/tie-break/usporedbe iz već egzaktno vrednovanih kandidata (results/work)."""
    old = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))
    cands = {}
    for v, lst in old["candidates"].items():
        cands[v] = []
        for c in lst:
            c = dict(c)
            c.pop("score", None)
            c["rows"] = [[list(m), list(e)] for m, e in (C.normalize_row(r) for r in C.read_rows(c["out"]))]
            cands[v].append(c)
    return conclude(cands, time.time() - old["seconds"], old["sa_params"]["D_weights"])


if __name__ == "__main__":
    sys.exit(conclude_only() if "--conclude-only" in sys.argv else main())
