#!/usr/bin/env python3
"""
arv_analysis.py - statistics for a personal Associative Remote Viewing (ARV) /
precognitive free-response experiment.

Core statistics use only the Python standard library (3.9+). numpy speeds up the
sequential-design simulations; pandas/openpyxl add an .xlsx export; matplotlib adds
plots. All three are optional.

Subcommands
-----------
  power       exact-binomial power and sample-size tables
  analyze     analyse a trials CSV (columns: see trials_template.csv / schema.sql)
  sequential  operating characteristics of a sequential Bayes-factor (SBF) design
  kelly       break-even hit rate, Kelly fraction, and a ruin simulation
  simulate    write a synthetic trials CSV (null or with an effect) to test the pipeline
  selftest    numerical checks of the statistics against closed forms

Examples
--------
  python arv_analysis.py power --chance 0.5 --edges 0.05 0.10 --alpha 0.05 0.005
  python arv_analysis.py simulate --n 200 --k 4 --p-true 0.25 --out sim.csv
  python arv_analysis.py analyze sim.csv --outdir results --prior-sd 0.05
  python arv_analysis.py sequential --k 4 --p1 0.30 --nmax 400 --sims 2000
  python arv_analysis.py kelly --p 0.55 --odds 1.90 --n-obs 100 --hits-obs 60

Conventions
-----------
  hit      : 1 if the trial's prediction was right (ARV) / the judge's top-ranked
             candidate was the feedback target (free-response), else 0
  pass     : 1 if the pre-registered pass rule withheld a prediction (excluded from the
             hit-rate test but always reported)
  chance   : 1 / n_candidates for each trial (exact under random target-outcome
             assignment, whatever the outcome base rates are)
  ES       : z / sqrt(N), the effect-size convention used in parapsychology meta-analyses
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:  # optional accelerator
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None

# ----------------------------------------------------------------------------------
# 1. Binomial machinery (stdlib only)
# ----------------------------------------------------------------------------------

def log_binom_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return -math.inf
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def _sum_pmf(start: int, stop: int, step: int, n: int, p: float) -> float:
    """Sum pmf from start toward stop (inclusive) with early termination once terms
    are negligible and decreasing."""
    total = 0.0
    prev = None
    i = start
    while (step > 0 and i <= stop) or (step < 0 and i >= stop):
        term = math.exp(log_binom_pmf(i, n, p))
        total += term
        if prev is not None and term < prev and term < 1e-18 * max(total, 1e-300):
            break
        prev = term
        i += step
    return total


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Bin(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    mode = int(math.floor((n + 1) * p))
    if k > mode:  # upper tail: terms decrease from k upward
        return min(1.0, _sum_pmf(k, n, +1, n, p))
    # lower part is the small one: 1 - P(X <= k-1), terms decrease from k-1 downward
    return max(0.0, 1.0 - _sum_pmf(k - 1, 0, -1, n, p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return 1.0 - binom_sf(k + 1, n, p)


def binom_test_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided p-value (sum of outcomes no more likely than the observed one)."""
    lp_obs = log_binom_pmf(k, n, p)
    tol = 1e-7
    total = 0.0
    for i in range(n + 1):
        lp = log_binom_pmf(i, n, p)
        if lp <= lp_obs + tol:
            total += math.exp(lp)
    return min(1.0, total)


def _bisect(f, lo: float, hi: float, iters: int = 80) -> float:
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> Tuple[float, float]:
    a = 1.0 - conf
    lo = 0.0 if k == 0 else _bisect(lambda p: binom_sf(k, n, p) - a / 2, 1e-12, 1 - 1e-12)
    hi = 1.0 if k == n else _bisect(lambda p: binom_cdf(k, n, p) - a / 2, 1e-12, 1 - 1e-12)
    return lo, hi


def wilson(k: int, n: int, conf: float = 0.95) -> Tuple[float, float]:
    z = norm_ppf(0.5 + conf / 2)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def poisson_binomial_sf(k: int, ps: Sequence[float]) -> float:
    """P(sum Bernoulli(p_i) >= k) by dynamic programming (exact null for trials that mix
    2-, 3- and 4-candidate designs)."""
    dist = [1.0]
    for p in ps:
        new = [0.0] * (len(dist) + 1)
        for j, v in enumerate(dist):
            new[j] += v * (1 - p)
            new[j + 1] += v * p
        dist = new
    return min(1.0, sum(dist[k:])) if k < len(dist) else 0.0


# ----------------------------------------------------------------------------------
# 2. Normal / beta helpers
# ----------------------------------------------------------------------------------

def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def norm_ppf(q: float) -> float:
    if not 0 < q < 1:
        raise ValueError("q must be in (0,1)")
    return _bisect(lambda x: norm_cdf(x) - q, -40, 40, iters=200)


def log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1) < 3e-15:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    return _bisect(lambda x: betainc(a, b, x) - q, 1e-12, 1 - 1e-12, iters=100)


def logsumexp(xs: Iterable[float]) -> float:
    xs = list(xs)
    m = max(xs)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in xs))


# ----------------------------------------------------------------------------------
# 3. Bayes factors for a hit rate
# ----------------------------------------------------------------------------------
# H0: p = p0 (chance).  H1: p has prior density pi(p).
# BF10 = integral L(p) pi(p) dp / L(p0).
# Priors (all for an above-chance edge, i.e. one-sided, except 'uniform'):
#   'uniform'      : Beta(1,1) on [0,1] (two-sided; the classic default)
#   'onesided'     : uniform on [p0, 1]
#   'halfnormal'   : delta = p - p0 ~ HalfNormal(sd), truncated at 1 - p0  (skeptical:
#                    an effect, if real, is probably small; sd 0.03-0.05 matches the
#                    ganzfeld / ARV meta-analytic range)
#   'normal'       : delta ~ Normal(mean, sd) truncated to delta > 0 (informed prior,
#                    e.g. mean 0.05 to mirror proponents' claimed ARV edge)

def prior_grid(kind: str, p0: float, sd: float = 0.05, mean: float = 0.05,
               m: int = 4001) -> Tuple[List[float], List[float]]:
    """Return grid points and log prior weights (normalised to sum 1 over the grid)."""
    if kind == "uniform":
        lo, hi = 0.0, 1.0
    else:
        lo, hi = p0, 1.0
    step = (hi - lo) / m
    pts = [lo + (i + 0.5) * step for i in range(m)]
    lw = []
    for p in pts:
        d = p - p0
        if kind in ("uniform", "onesided"):
            lw.append(0.0)
        elif kind == "halfnormal":
            lw.append(-0.5 * (d / sd) ** 2)
        elif kind == "normal":
            lw.append(-0.5 * ((d - mean) / sd) ** 2)
        else:
            raise ValueError(f"unknown prior {kind}")
    z = logsumexp(lw)
    return pts, [w - z for w in lw]


def bf10_hits(k: int, n: int, p0: float, kind: str = "halfnormal", sd: float = 0.05,
              mean: float = 0.05, m: int = 4001) -> float:
    pts, lw = prior_grid(kind, p0, sd, mean, m)
    l0 = k * math.log(p0) + (n - k) * math.log1p(-p0)
    l1 = logsumexp(w + k * math.log(p) + (n - k) * math.log1p(-p) for p, w in zip(pts, lw))
    return math.exp(l1 - l0)


def bf10_beta_closed(k: int, n: int, p0: float, a: float = 1.0, b: float = 1.0,
                     onesided: bool = False) -> float:
    """Closed form with a Beta(a,b) prior (optionally truncated to p > p0)."""
    l0 = k * math.log(p0) + (n - k) * math.log1p(-p0)
    l1 = log_beta(k + a, n - k + b) - log_beta(a, b)
    if onesided:
        num = 1 - betainc(k + a, n - k + b, p0)
        den = 1 - betainc(a, b, p0)
        l1 += math.log(max(num, 1e-300)) - math.log(den)
    return math.exp(l1 - l0)


def posterior_summary(k: int, n: int, a: float = 1.0, b: float = 1.0,
                      thresholds: Sequence[float] = ()) -> Dict[str, float]:
    A, B = a + k, b + n - k
    out = {"post_mean": A / (A + B), "cri95_lo": beta_ppf(0.025, A, B),
           "cri95_hi": beta_ppf(0.975, A, B)}
    for t in thresholds:
        out[f"P(p>{t:.4g})"] = 1 - betainc(A, B, t)
    return out


# ----------------------------------------------------------------------------------
# 4. Rank and randomisation tests (for 3+ candidate designs)
# ----------------------------------------------------------------------------------

def sum_of_ranks_test(ranks: Sequence[int], n_cand: int) -> Dict[str, float]:
    """Ranks of the feedback target (1 = judged best). Under H0 each rank is uniform on
    1..n_cand. Exact one-sided p = P(S <= s_obs) by convolution."""
    t = len(ranks)
    s_obs = sum(ranks)
    dist = {0: 1.0}
    for _ in range(t):
        nd: Dict[int, float] = {}
        for s, pr in dist.items():
            for r in range(1, n_cand + 1):
                nd[s + r] = nd.get(s + r, 0.0) + pr / n_cand
        dist = nd
    p_exact = sum(pr for s, pr in dist.items() if s <= s_obs)
    mu = t * (n_cand + 1) / 2
    var = t * (n_cand ** 2 - 1) / 12
    z = (mu - s_obs) / math.sqrt(var)
    return {"trials": t, "sum_ranks": s_obs, "mean_rank": s_obs / t,
            "expected_mean_rank": (n_cand + 1) / 2, "z": z, "ES_z_over_sqrtN": z / math.sqrt(t),
            "p_one_sided_exact": p_exact}


def randomisation_test(score_rows: Sequence[Sequence[float]], true_idx: Sequence[int],
                       n_perm: int = 20000, seed: int = 1) -> Dict[str, float]:
    """Continuous judging scores (e.g. CLIP cosine similarity of session vs each
    candidate). Statistic: sum over trials of (score_true - mean score of the others).
    The null distribution re-draws which candidate was 'true' uniformly per trial,
    exactly mirroring the random target selection."""
    def stat(idx: Sequence[int]) -> float:
        s = 0.0
        for row, i in zip(score_rows, idx):
            others = [v for j, v in enumerate(row) if j != i]
            s += row[i] - sum(others) / len(others)
        return s
    obs = stat(true_idx)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        idx = [rng.randrange(len(r)) for r in score_rows]
        if stat(idx) >= obs:
            ge += 1
    return {"trials": len(score_rows), "statistic": obs, "p_one_sided": (ge + 1) / (n_perm + 1)}


# ----------------------------------------------------------------------------------
# 5. Power and sample size
# ----------------------------------------------------------------------------------

def critical_k(n: int, p0: float, alpha: float) -> int:
    """Smallest k with P(X >= k | p0) <= alpha."""
    lo, hi = 0, n + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if binom_sf(mid, n, p0) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return lo


def exact_power(n: int, p0: float, p1: float, alpha: float) -> float:
    return binom_sf(critical_k(n, p0, alpha), n, p1)


def n_normal_approx(p0: float, p1: float, alpha: float, power: float) -> int:
    za, zb = norm_ppf(1 - alpha), norm_ppf(power)
    n = ((za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2
    return int(math.ceil(n))


def n_required(p0: float, p1: float, alpha: float, power: float) -> int:
    """Smallest n whose exact one-sided binomial test reaches the power (searched around
    the normal approximation; the exact power curve is saw-toothed)."""
    guess = n_normal_approx(p0, p1, alpha, power)
    lo = max(5, int(guess * 0.7))
    for n in range(lo, int(guess * 1.6) + 20):
        if exact_power(n, p0, p1, alpha) >= power:
            return n
    return -1


def two_prop_n_per_group(p1: float, p2: float, alpha: float, power: float) -> int:
    za, zb = norm_ppf(1 - alpha), norm_ppf(power)
    pb = (p1 + p2) / 2
    n = ((za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2)))
         / (p1 - p2)) ** 2
    return int(math.ceil(n))


def cmd_power(args) -> None:
    rows = []
    for chance in args.chance:
        for edge in args.edges:
            p1 = chance + edge
            for alpha in args.alpha:
                n = n_required(chance, p1, alpha, args.power)
                rows.append({"chance": round(chance, 4), "p_true": round(p1, 4), "edge": edge,
                             "alpha_one_sided": alpha, "power": args.power, "n_trials": n,
                             "n_normal_approx": n_normal_approx(chance, p1, alpha, args.power)})
    print_table(rows)
    print("\nMinimum detectable hit rate with a fixed N (80% power, one-sided alpha):")
    mdr = []
    for chance in args.chance:
        for n in args.fixed_n:
            for alpha in args.alpha:
                lo, hi = chance, 0.999
                p = _bisect(lambda q: exact_power(n, chance, q, alpha) - 0.8, lo + 1e-6, hi, 40)
                mdr.append({"chance": round(chance, 4), "N": n, "alpha": alpha,
                            "min_detectable_p": round(p, 4), "edge": round(p - chance, 4)})
    print_table(mdr)
    if args.two_group:
        print("\nTwo-condition comparison (per-group n, normal approx):")
        tg = []
        for chance in args.chance:
            for edge in args.edges:
                tg.append({"p_control": chance, "p_treatment": round(chance + edge, 4),
                           "alpha": 0.05, "power": args.power,
                           "n_per_group": two_prop_n_per_group(chance + edge, chance, 0.05, args.power)})
        print_table(tg)


# ----------------------------------------------------------------------------------
# 6. Sequential designs
# ----------------------------------------------------------------------------------

def sequential_bf_sim(p0: float, p_true: float, prior_sd: float, nmin: int, nmax: int,
                      upper: float, lower: float, sims: int, seed: int = 7,
                      check_every: int = 1) -> Dict[str, float]:
    """Simulate a sequential Bayes-factor design with a half-normal (skeptical) prior.
    Returns the share of runs that stop for H1, for H0, or reach nmax undecided, and the
    average number of trials used."""
    pts, lw = prior_grid("halfnormal", p0, prior_sd, m=600)
    rng_seed = seed
    if np is not None:
        rng = np.random.default_rng(rng_seed)
        P = np.array(pts)
        LW = np.array(lw)
        lp, l1p = np.log(P), np.log1p(-P)
        lp0, l1p0 = math.log(p0), math.log1p(-p0)
        loglik = np.zeros((sims, len(pts)))
        ll0 = np.zeros(sims)
        decided = np.zeros(sims, dtype=int)  # 0 undecided, 1 H1, -1 H0
        n_used = np.full(sims, nmax)
        for t in range(1, nmax + 1):
            hits = rng.random(sims) < p_true
            loglik += np.where(hits[:, None], lp[None, :], l1p[None, :])
            ll0 += np.where(hits, lp0, l1p0)
            if t < nmin or t % check_every:
                continue
            a = loglik + LW[None, :]
            mx = a.max(axis=1)
            l1 = mx + np.log(np.exp(a - mx[:, None]).sum(axis=1))
            lbf = l1 - ll0
            open_ = decided == 0
            up = open_ & (lbf >= math.log(upper))
            dn = open_ & (lbf <= math.log(lower))
            decided[up] = 1
            decided[dn] = -1
            n_used[up | dn] = t
            if not (decided == 0).any():
                break
        return {"p_true": p_true, "stop_H1": float((decided == 1).mean()),
                "stop_H0": float((decided == -1).mean()),
                "undecided_at_nmax": float((decided == 0).mean()),
                "mean_trials": float(n_used.mean())}
    # pure-python fallback (slower): coarser grid
    rng = random.Random(rng_seed)
    res = {"H1": 0, "H0": 0, "none": 0}
    used = 0
    for _ in range(sims):
        k = 0
        out = "none"
        nu = nmax
        for t in range(1, nmax + 1):
            k += rng.random() < p_true
            if t >= nmin and t % check_every == 0:
                bf = bf10_hits(k, t, p0, "halfnormal", prior_sd, m=300)
                if bf >= upper:
                    out, nu = "H1", t
                    break
                if bf <= lower:
                    out, nu = "H0", t
                    break
        res[out] += 1
        used += nu
    return {"p_true": p_true, "stop_H1": res["H1"] / sims, "stop_H0": res["H0"] / sims,
            "undecided_at_nmax": res["none"] / sims, "mean_trials": used / sims}


def optional_stopping_fpr(p0: float, nmax: int, alpha: float, sims: int, look_every: int,
                          seed: int = 11) -> float:
    """False-positive rate of the 'peek after every look and stop at p < alpha' habit,
    under the null. Shows why fixed-N or Bayesian sequential designs are needed."""
    rng = random.Random(seed)
    crit = {}
    fp = 0
    for _ in range(sims):
        k = 0
        for t in range(1, nmax + 1):
            k += rng.random() < p0
            if t % look_every == 0 and t >= 10:
                if t not in crit:
                    crit[t] = critical_k(t, p0, alpha)
                if k >= crit[t]:
                    fp += 1
                    break
    return fp / sims


def cmd_sequential(args) -> None:
    p0 = 1.0 / args.k
    rows = []
    for p in [p0] + list(args.p1):
        r = sequential_bf_sim(p0, p, args.prior_sd, args.nmin, args.nmax, args.upper,
                              args.lower, args.sims, check_every=args.check_every)
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Sequential BF design: chance={p0:.3f}, half-normal prior sd={args.prior_sd}, "
          f"stop if BF10>={args.upper} or <={args.lower}, nmin={args.nmin}, nmax={args.nmax}")
    print_table(rows)
    fpr = optional_stopping_fpr(p0, args.nmax, 0.05, min(args.sims, 4000), args.look_every)
    print(f"\nFor comparison: peeking every {args.look_every} trials and stopping at "
          f"p<0.05 gives a false-positive rate of {fpr:.3f} under the null "
          f"(nominal 0.05).")


# ----------------------------------------------------------------------------------
# 7. Kelly / break-even / ruin
# ----------------------------------------------------------------------------------

def kelly_fraction(p: float, decimal_odds: float) -> float:
    b = decimal_odds - 1
    return max(0.0, (b * p - (1 - p)) / b)


def bayes_kelly(k: int, n: int, decimal_odds: float, a: float = 1, b_: float = 1,
                grid: int = 2001) -> Tuple[float, float]:
    """Fraction maximising posterior-expected log growth (Beta posterior on p)."""
    A, B = a + k, b_ + n - k
    ps = [(i + 0.5) / grid for i in range(grid)]
    lw = [(A - 1) * math.log(p) + (B - 1) * math.log1p(-p) for p in ps]
    z = logsumexp(lw)
    w = [math.exp(x - z) for x in lw]
    bo = decimal_odds - 1
    best_f, best_g = 0.0, 0.0
    for i in range(0, 501):
        f = i / 1000.0  # 0 .. 0.5
        g = sum(wi * (p * math.log1p(bo * f) + (1 - p) * math.log1p(-f)) for p, wi in zip(ps, w))
        if g > best_g:
            best_f, best_g = f, g
    return best_f, best_g


def bayes_kelly_skeptical(k: int, n: int, decimal_odds: float, p0: float, prior_sd: float,
                          prior_odds: float) -> Tuple[float, float]:
    """Kelly fraction under a spike-and-slab prior: P(H0: p = p0) vs H1: p - p0 ~
    HalfNormal(prior_sd), with prior odds H1:H0 = prior_odds. Returns (fraction,
    posterior P(H1))."""
    pts, lw = prior_grid("halfnormal", p0, prior_sd, m=1001)
    lpost = [w + k * math.log(p) + (n - k) * math.log1p(-p) for p, w in zip(pts, lw)]
    z = logsumexp(lpost)
    w = [math.exp(x - z) for x in lpost]
    bf = bf10_hits(k, n, p0, "halfnormal", prior_sd)
    p1 = bf * prior_odds / (1 + bf * prior_odds)
    bo = decimal_odds - 1
    best_f, best_g = 0.0, 0.0
    for i in range(0, 501):
        f = i / 1000.0
        g0 = p0 * math.log1p(bo * f) + (1 - p0) * math.log1p(-f)
        g1 = sum(wi * (p * math.log1p(bo * f) + (1 - p) * math.log1p(-f)) for p, wi in zip(pts, w))
        g = (1 - p1) * g0 + p1 * g1
        if g > best_g:
            best_f, best_g = f, g
    return best_f, p1


def ruin_sim(p_true: float, decimal_odds: float, fraction: float, bets: int, sims: int,
             ruin_level: float = 0.2, seed: int = 3) -> Dict[str, float]:
    rng = random.Random(seed)
    bo = decimal_odds - 1
    ruined = 0
    finals = []
    for _ in range(sims):
        w = 1.0
        hit_floor = False
        for _ in range(bets):
            stake = w * fraction
            w += stake * bo if rng.random() < p_true else -stake
            if w <= ruin_level:
                hit_floor = True
        ruined += hit_floor
        finals.append(w)
    finals.sort()
    return {"p_true": p_true, "fraction": fraction, "bets": bets,
            f"P(bankroll ever <= {ruin_level:g})": ruined / sims,
            "median_final": finals[len(finals) // 2], "p10_final": finals[len(finals) // 10]}


def cmd_kelly(args) -> None:
    be = 1 / args.odds
    print(f"Decimal odds {args.odds}: break-even hit rate = {be:.4f}")
    f = kelly_fraction(args.p, args.odds)
    print(f"Kelly fraction if p were known to be {args.p}: {f:.4f} of bankroll per bet")
    if args.n_obs:
        fb, g = bayes_kelly(args.hits_obs, args.n_obs, args.odds)
        post = posterior_summary(args.hits_obs, args.n_obs, thresholds=[be])
        print(f"Observed {args.hits_obs}/{args.n_obs}: posterior mean {post['post_mean']:.3f}, "
              f"95% CrI [{post['cri95_lo']:.3f}, {post['cri95_hi']:.3f}], "
              f"P(p > break-even) = {post[f'P(p>{be:.4g})']:.3f}")
        print(f"Bayes-Kelly fraction (uniform prior, parameter uncertainty included): {fb:.3f}")
        for odds_ in args.prior_odds:
            fs, p1 = bayes_kelly_skeptical(args.hits_obs, args.n_obs, args.odds, args.chance,
                                           args.prior_sd, odds_)
            print(f"Skeptical Bayes-Kelly (prior odds H1:H0 = {odds_:g}, half-normal sd "
                  f"{args.prior_sd}): posterior P(H1) = {p1:.3f}, fraction = {fs:.3f}")
    print("\nRuin simulation (bankroll path), 'ruin' = falling to 20% of start at any point:")
    rows = []
    for p_true in sorted(set([0.5, be, args.p])):
        for frac in [f, f / 2, f / 4]:
            if frac <= 0:
                continue
            rows.append({k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in ruin_sim(p_true, args.odds, frac, args.bets, args.sims).items()})
    print_table(rows)


# ----------------------------------------------------------------------------------
# 8. Trials CSV: simulate and analyse
# ----------------------------------------------------------------------------------

FACTORS = ["cond_meditation", "cond_breathing", "cond_caffeine"]


def cmd_simulate(args) -> None:
    rng = random.Random(args.seed)
    labels = "ABCDEFGH"[: args.k]
    rows = []
    for i in range(args.n):
        cond = {f: (i // (2 ** j)) % 2 for j, f in enumerate(FACTORS)}
        # optional effect: meditation adds args.med_effect to the hit probability
        p = args.p_true + (args.med_effect if cond["cond_meditation"] else 0.0)
        p = min(max(p, 0.0), 1.0)
        true_lab = rng.choice(labels)
        if rng.random() < p:
            top = true_lab
        else:
            top = rng.choice([x for x in labels if x != true_lab])
        others = [x for x in labels if x != top]
        rng.shuffle(others)
        order = [top] + others
        rank_true = order.index(true_lab) + 1
        scores = {lab: round(rng.gauss(0.25, 0.02) + (0.03 if lab == top else 0), 4) for lab in labels}
        rows.append({
            "trial_id": f"T{i + 1:04d}", "protocol": "rng_precog" if args.k > 2 else "arv_binary",
            "viewer_id": "V1", "judge_method": "simulated", "n_candidates": args.k,
            "feedback_label": true_lab, "judge_top_label": top, "rank_of_feedback_target": rank_true,
            "scores_json": json.dumps(scores), "pass": 0, "hit": int(top == true_lab),
            **cond, "block_id": i // 8 + 1, "confidence": rng.randint(0, 100),
        })
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} trials to {args.out}")


def _int(x, default=None):
    try:
        return int(float(x))
    except Exception:
        return default


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2x2 table [[a,b],[c,d]] (rows = groups, cols = hit/miss)."""
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2

    def lp(x):
        return (math.lgamma(r1 + 1) - math.lgamma(x + 1) - math.lgamma(r1 - x + 1)
                + math.lgamma(r2 + 1) - math.lgamma(c1 - x + 1) - math.lgamma(r2 - c1 + x + 1)
                - (math.lgamma(n + 1) - math.lgamma(c1 + 1) - math.lgamma(n - c1 + 1)))
    obs = lp(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(math.exp(lp(x)) for x in range(lo, hi + 1) if lp(x) <= obs + 1e-7))


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def logistic_irls(X: List[List[float]], y: List[int], iters: int = 50):
    """Plain logistic regression (needs numpy). Returns (beta, se)."""
    if np is None:
        return None
    Xa, ya = np.array(X, float), np.array(y, float)
    beta = np.zeros(Xa.shape[1])
    for _ in range(iters):
        eta = Xa @ beta
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-12
        H = Xa.T @ (Xa * W[:, None])
        g = Xa.T @ (ya - mu)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    cov = np.linalg.inv(H)
    return beta, np.sqrt(np.diag(cov))


def analyse_rows(rows: List[dict], prior_sd: float, prior_odds: float) -> Dict[str, object]:
    used = [r for r in rows if _int(r.get("pass"), 0) == 0 and r.get("hit", "") != ""]
    passes = len(rows) - len(used)
    hits = [_int(r["hit"]) for r in used]
    ks = [_int(r.get("n_candidates"), 2) for r in used]
    n, k = len(hits), sum(hits)
    p0s = [1 / kk for kk in ks]
    same_k = len(set(ks)) == 1
    p0 = p0s[0] if same_k else sum(p0s) / n
    res: Dict[str, object] = {"trials_total": len(rows), "passes": passes, "trials_scored": n,
                              "hits": k, "hit_rate": k / n if n else float("nan"),
                              "chance": p0}
    if not n:
        return res
    p_one = binom_sf(k, n, p0) if same_k else poisson_binomial_sf(k, p0s)
    z = (k - sum(p0s)) / math.sqrt(sum(p * (1 - p) for p in p0s))
    res.update({"p_one_sided_exact": p_one,
                "p_two_sided_exact": binom_test_two_sided(k, n, p0) if same_k else float("nan"),
                "z": z, "ES_z_over_sqrtN": z / math.sqrt(n), "cohens_h": 2 * math.asin(math.sqrt(k / n)) - 2 * math.asin(math.sqrt(p0))})
    lo, hi = clopper_pearson(k, n)
    res.update({"cp95_lo": lo, "cp95_hi": hi})
    bf_s = bf10_hits(k, n, p0, "halfnormal", prior_sd)
    bf_u = bf10_hits(k, n, p0, "onesided")
    bf_t = bf10_hits(k, n, p0, "uniform")
    res.update({f"BF10_halfnormal_sd{prior_sd}": bf_s, "BF10_onesided_uniform": bf_u,
                "BF10_uniform_two_sided": bf_t,
                f"posterior_P(H1)_prior_odds_{prior_odds:g}": bf_s * prior_odds / (1 + bf_s * prior_odds)})
    res.update({f"post_{kk}": vv for kk, vv in posterior_summary(k, n, thresholds=[p0]).items()})
    # ranks
    rk = [(_int(r.get("rank_of_feedback_target")), _int(r.get("n_candidates"))) for r in used]
    rk = [(a, b) for a, b in rk if a and b and b > 2]
    if rk and len(set(b for _, b in rk)) == 1 and len(rk) <= 3000:
        res["rank_test"] = sum_of_ranks_test([a for a, _ in rk], rk[0][1])
    # continuous scores
    sc, ti = [], []
    for r in used:
        try:
            s = json.loads(r.get("scores_json") or "{}")
            labs = sorted(s)
            if len(labs) >= 2 and r.get("feedback_label") in s:
                sc.append([float(s[x]) for x in labs])
                ti.append(labs.index(r["feedback_label"]))
        except Exception:
            pass
    if sc:
        res["randomisation_test"] = randomisation_test(sc, ti, n_perm=5000)
    # factors
    fac = {}
    pv = {}
    for f in FACTORS:
        if not used or f not in used[0]:
            continue
        g1 = [h for r, h in zip(used, hits) if _int(r.get(f)) == 1]
        g0 = [h for r, h in zip(used, hits) if _int(r.get(f)) == 0]
        if g1 and g0:
            a, b, c, d = sum(g1), len(g1) - sum(g1), sum(g0), len(g0) - sum(g0)
            p = fisher_exact_two_sided(a, b, c, d)
            pv[f] = p
            fac[f] = {"hit_rate_on": a / len(g1), "n_on": len(g1), "hit_rate_off": c / len(g0),
                      "n_off": len(g0), "diff": a / len(g1) - c / len(g0), "fisher_p_two_sided": p}
    for f, adj in holm(pv).items():
        fac[f]["holm_adjusted_p"] = adj
    res["factors"] = fac
    if np is not None and fac:
        X = [[1.0] + [float(_int(r.get(f), 0)) for f in fac] for r in used]
        fit = logistic_irls(X, hits)
        if fit is not None:
            beta, se = fit
            names = ["intercept"] + list(fac)
            res["logistic"] = {nm: {"coef": float(bt), "se": float(s),
                                    "odds_ratio": math.exp(bt),
                                    "or95_lo": math.exp(bt - 1.96 * s), "or95_hi": math.exp(bt + 1.96 * s)}
                               for nm, bt, s in zip(names, beta, se)}
            res["logistic_note"] = ("intercept log-odds under chance = "
                                    f"{math.log(p0 / (1 - p0)):.3f}; factor ORs are exploratory")
    # cumulative trajectory
    traj = []
    kk = 0
    for i, h in enumerate(hits, 1):
        kk += h
        if i % max(1, n // 50) == 0 or i == n:
            traj.append({"n": i, "hits": kk, "hit_rate": kk / i,
                         "BF10": bf10_hits(kk, i, p0, "halfnormal", prior_sd, m=1001)})
    res["trajectory"] = traj
    return res


def cmd_analyze(args) -> None:
    with open(args.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    res = analyse_rows(rows, args.prior_sd, args.prior_odds)
    os.makedirs(args.outdir, exist_ok=True)
    flat = {k: v for k, v in res.items() if not isinstance(v, (dict, list))}
    print("== Overall ==")
    for k, v in flat.items():
        print(f"  {k:45s} {fmt(v)}")
    for key in ("rank_test", "randomisation_test"):
        if key in res:
            print(f"== {key} ==")
            for k, v in res[key].items():
                print(f"  {k:45s} {fmt(v)}")
    if res.get("factors"):
        print("== Factors (exploratory unless pre-registered as primary) ==")
        print_table([{"factor": f, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}}
                     for f, d in res["factors"].items()])
    if res.get("logistic"):
        print("== Logistic regression ==")
        print_table([{"term": t, **{k: round(v, 4) for k, v in d.items()}} for t, d in res["logistic"].items()])
        print("  " + res["logistic_note"])
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)
    with open(os.path.join(args.outdir, "summary_overall.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k, v in flat.items():
            w.writerow([k, v])
    if res.get("trajectory"):
        with open(os.path.join(args.outdir, "trajectory.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(res["trajectory"][0]))
            w.writeheader()
            w.writerows(res["trajectory"])
    write_xlsx(res, os.path.join(args.outdir, "summary.xlsx"))
    plot(res, args.outdir)
    print(f"\nwrote summary.json, summary_overall.csv, trajectory.csv (+ xlsx/plots if libraries present) to {args.outdir}")


def write_xlsx(res: dict, path: str) -> None:
    try:
        import pandas as pd  # type: ignore
    except Exception:
        print("  (pandas not installed: skipping .xlsx)")
        return
    try:
        with pd.ExcelWriter(path) as xw:
            flat = {k: v for k, v in res.items() if not isinstance(v, (dict, list))}
            pd.DataFrame(list(flat.items()), columns=["metric", "value"]).to_excel(xw, sheet_name="overall", index=False)
            if res.get("factors"):
                pd.DataFrame(res["factors"]).T.to_excel(xw, sheet_name="factors")
            if res.get("trajectory"):
                pd.DataFrame(res["trajectory"]).to_excel(xw, sheet_name="trajectory", index=False)
            for key in ("rank_test", "randomisation_test"):
                if key in res:
                    pd.DataFrame(list(res[key].items()), columns=["metric", "value"]).to_excel(xw, sheet_name=key[:31], index=False)
    except Exception as e:  # openpyxl missing or other
        print(f"  (xlsx export skipped: {e})")


def plot(res: dict, outdir: str) -> None:
    try:
        import matplotlib  # type: ignore
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        print("  (matplotlib not installed: skipping plots)")
        return
    tr = res.get("trajectory") or []
    if not tr:
        return
    n = [t["n"] for t in tr]
    hr = [t["hit_rate"] for t in tr]
    lo = [clopper_pearson(t["hits"], t["n"])[0] for t in tr]
    hi = [clopper_pearson(t["hits"], t["n"])[1] for t in tr]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(n, hr, label="cumulative hit rate")
    ax[0].fill_between(n, lo, hi, alpha=0.2, label="95% Clopper-Pearson")
    ax[0].axhline(res["chance"], ls="--", color="k", label="chance")
    ax[0].set_xlabel("scored trials")
    ax[0].legend()
    ax[1].semilogy(n, [t["BF10"] for t in tr])
    for y in (1 / 10, 1, 10):
        ax[1].axhline(y, ls=":", color="grey")
    ax[1].set_xlabel("scored trials")
    ax[1].set_ylabel("BF10 (skeptical prior)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "trajectory.png"), dpi=150)


# ----------------------------------------------------------------------------------
# 9. Utilities and self-test
# ----------------------------------------------------------------------------------

def fmt(v) -> str:
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.4f}"
    return str(v)


def print_table(rows: List[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    for r in rows[1:]:
        for c in r:
            if c not in cols:
                cols.append(c)
    widths = {c: max(len(c), *(len(fmt(r.get(c, ""))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(fmt(r.get(c, "")).ljust(widths[c]) for c in cols))


def cmd_selftest(_args) -> None:
    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  [{'ok' if good else 'FAIL'}] {name}: got {got:.6g}, want {want:.6g}")
    # binomial tail: P(X>=7 | n=7, .5) = 1/128
    check("binom_sf(7,7,.5)", binom_sf(7, 7, 0.5), 1 / 128, 1e-12)
    # P(X>=60 | n=100, .5) = 0.0284439668...
    check("binom_sf(60,100,.5)", binom_sf(60, 100, 0.5), 0.028443966820490392, 1e-10)
    check("binom_sf(30,100,.5)", binom_sf(30, 100, 0.5), 1 - binom_cdf(29, 100, 0.5), 1e-12)
    # two-sided p for 60/100 = 0.0568878...
    check("two-sided 60/100", binom_test_two_sided(60, 100, 0.5), 0.056887933640980784, 1e-9)
    lo, hi = clopper_pearson(60, 100)
    check("CP lower 60/100", lo, 0.4972092, 2e-6)
    check("CP upper 60/100", hi, 0.6967052, 2e-6)
    check("betainc(2,3,.4)", betainc(2, 3, 0.4), 0.5248, 1e-10)
    # BF with uniform prior: numeric grid vs closed form
    check("BF uniform grid vs closed", bf10_hits(60, 100, 0.5, "uniform", m=20001),
          bf10_beta_closed(60, 100, 0.5), 1e-3 * bf10_beta_closed(60, 100, 0.5))
    check("BF one-sided grid vs closed", bf10_hits(60, 100, 0.5, "onesided", m=20001),
          bf10_beta_closed(60, 100, 0.5, onesided=True), 1e-3 * bf10_beta_closed(60, 100, 0.5, onesided=True))
    check("poisson-binomial == binomial", poisson_binomial_sf(30, [0.25] * 100), binom_sf(30, 100, 0.25), 1e-12)
    check("norm_ppf(.975)", norm_ppf(0.975), 1.959963984540054, 1e-9)
    check("fisher symmetric", fisher_exact_two_sided(5, 5, 5, 5), 1.0, 1e-12)
    # Fisher exact for [[8,2],[1,5]] two-sided = 0.03496503...
    check("fisher [[8,2],[1,5]]", fisher_exact_two_sided(8, 2, 1, 5), 0.034965034965035, 1e-9)
    # sum of ranks: one trial with rank 1 of 4 -> p = 1/4
    check("rank test p", sum_of_ranks_test([1], 4)["p_one_sided_exact"], 0.25, 1e-12)
    check("kelly even money p=.6", kelly_fraction(0.6, 2.0), 0.2, 1e-12)
    print("selftest:", "PASSED" if ok else "FAILED")
    if not ok:
        sys.exit(1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("power", help="power / sample-size tables")
    p.add_argument("--chance", type=float, nargs="+", default=[0.5, 1 / 3, 0.25])
    p.add_argument("--edges", type=float, nargs="+", default=[0.05, 0.10])
    p.add_argument("--alpha", type=float, nargs="+", default=[0.05, 0.005])
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--fixed-n", type=int, nargs="+", default=[100, 200, 400])
    p.add_argument("--two-group", action="store_true", help="also print two-condition n")
    p.set_defaults(func=cmd_power)

    p = sub.add_parser("analyze", help="analyse a trials CSV")
    p.add_argument("csv")
    p.add_argument("--outdir", default="arv_results")
    p.add_argument("--prior-sd", type=float, default=0.05, help="half-normal prior sd on the edge")
    p.add_argument("--prior-odds", type=float, default=0.01, help="prior odds H1:H0 for the posterior")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("sequential", help="sequential Bayes-factor design simulation")
    p.add_argument("--k", type=int, default=4, help="candidates per trial (chance = 1/k)")
    p.add_argument("--p1", type=float, nargs="+", default=[0.30, 0.35])
    p.add_argument("--prior-sd", type=float, default=0.05)
    p.add_argument("--nmin", type=int, default=50)
    p.add_argument("--nmax", type=int, default=400)
    p.add_argument("--upper", type=float, default=10.0)
    p.add_argument("--lower", type=float, default=0.1)
    p.add_argument("--sims", type=int, default=2000)
    p.add_argument("--check-every", type=int, default=1)
    p.add_argument("--look-every", type=int, default=10)
    p.set_defaults(func=cmd_sequential)

    p = sub.add_parser("kelly", help="break-even, Kelly and ruin")
    p.add_argument("--p", type=float, default=0.55, help="assumed hit rate")
    p.add_argument("--odds", type=float, default=1.90, help="decimal odds net of costs")
    p.add_argument("--n-obs", type=int, default=0)
    p.add_argument("--hits-obs", type=int, default=0)
    p.add_argument("--bets", type=int, default=200)
    p.add_argument("--sims", type=int, default=2000)
    p.add_argument("--chance", type=float, default=0.5, help="null hit rate for the skeptical prior")
    p.add_argument("--prior-sd", type=float, default=0.05)
    p.add_argument("--prior-odds", type=float, nargs="+", default=[1.0, 0.1, 0.01])
    p.set_defaults(func=cmd_kelly)

    p = sub.add_parser("simulate", help="write a synthetic trials CSV")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--p-true", type=float, default=0.25)
    p.add_argument("--med-effect", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="sim_trials.csv")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("selftest", help="numerical checks")
    p.set_defaults(func=cmd_selftest)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
