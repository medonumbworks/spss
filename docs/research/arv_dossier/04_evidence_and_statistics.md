# 04 — Evidence quality and statistics (scope section 7)

## 7.1 The evidence, positive and skeptical

| Line of evidence | Positive reading | Skeptical reading | Net grade |
|---|---|---|---|
| **Stargate / SAIC** | Utts 1996 (JSE 10:3–30): an effect that is real, small to medium, ES ≈ 0.2, consistent across labs *(SRI 770 sessions, ES 0.209; SAIC 445 sessions, ES 0.230; secondary)* | Hyman 1996: not chance, but not shown to be paranormal; same investigators; no independent replication; early cueing (Marks and Kammann 1978). AIR: **no operational value** | C |
| **Ganzfeld** | Storm et al. 2010: ES 0.142 (29 studies). 2020 update: combined ES 0.133 (about 31% hit rate vs 25%). Tressoldi and Storm 2024 registered-report meta-analysis: ES ≈ 0.08 (0.04–0.12); passes 4 publication-bias tests; no decline | Milton and Wiseman 1999: 30 studies, ES 0.013, p = 0.24 (disputed by Storm and Ertel 2001). Hyman 2010 critique. Rouder et al. 2013: evidence concentrated in manually randomised studies. Bierman et al. 2016 PLoS ONE 11(5):e0153049: questionable research practices (QRPs) plausibly inflate the effect, though p = 0.003 remained after modelling them | C/B (contested) |
| **RV meta-analysis** | Tressoldi and Katz 2023: 36 studies, ES 0.34 (0.22–0.45) | Proponent authors; pre-registration rare; heterogeneous judging; ARV judge reliability low | C |
| **Bem 2011 "Feeling the Future"** | Bem et al. 2015 F1000Research: 90 experiments, 33 labs, z = 6.40, g = 0.09 | Galak et al. 2012 JPSP 103(6):933–948: 7 experiments, N = 3,289, d = 0.04. Ritchie, Wiseman and French 2012: 3 failures. Wagenmakers et al. 2011 JPSP 100(3):426–432: weak evidence by Bayes factors. Mühmenthaler et al. 2022: more than 2,000 participants, null. **Transparent Psi Project** (Kekecs et al. 2023 R Soc Open Sci, doi:10.1098/rsos.191375): 37,836 trials, **49.89%** vs 53.07% in Bem; strong evidence for the null against a Bem-sized effect | **F** |
| **Presentiment** | Mossbridge, Tressoldi and Utts 2012 Front Psychol: 26 studies, ES 0.21 | Expectation bias and anticipatory artefacts; analytic flexibility | C |
| **Dream ESP** | 50 studies, ES 0.20 | Decline from 0.33 to 0.14; reanalysis r = 0.07 | C |
| **Experimenter effects** | Wiseman and Schlitz 1997: the believer got an effect, the skeptic none | Joint replication failed (Schlitz et al. 2006 BJP 97(3):313–322) | C |
| **Pre-registration** | — | EJP registered reports: **8.4%** significant vs **28.4%** unregistered (Wiseman, Watt and Kornbrot 2019 PeerJ). KPU registry: **16% vs 46.6%** (PeerJ 2026) | B (evidence that flexibility inflates results) |
| **Mainstream overview** | Cardeña 2018 Am Psychol 73(5):663–677: the evidence is comparable to other psychology fields | Reber and Alcock 2019: physics makes psi implausible, so the prior must be very low | — |

**Clear statement (requested):** *No ARV method for financial markets, sports or lotteries has been independently shown to beat chance after costs.* The best prospective test (Firefly 2018: 177 trades, 48%) was at chance and lost money. The positive series are short (7/7, 9/9, 6/7), single-team (Müller 38/48) or single-operator and self-judged (Kolodziejzyk 172/285). The early successes later failed to continue (Harary and Targ; Smith, Laham and Moddel).

## 7.2 Statistical traps in ARV

| Trap | How it inflates | Defence |
|---|---|---|
| Optional stopping | Peeking every 10 trials at p < 0.05 gives a **21.0%** false-positive rate (k = 4, max N = 400) or **24.8%** (k = 2, max N = 600) in simulation | A pre-registered fixed N, or a sequential Bayes factor with simulated error rates |
| Forking paths (judge, viewer, project, instrument, condition) | Every reanalysis option is a hidden test | One pre-registered primary test; all others labelled exploratory, with Holm correction |
| Passes chosen after the fact | Skipping trials you sense are wrong | Pass rule fixed in advance (score margin), recorded **before** the outcome |
| Wrong null | Using 50% when passes, ties or mixed k change the null | Exact null for each trial: Poisson-binomial for mixed k (in the script) |
| Non-independence | One session judged against several outcomes; repeated targets | One trial = one session = one prediction; exclude recently used targets |
| Publication / file-drawer bias (your own) | Remembering hits and forgetting misses | Ledger with hash chain; count all trials |
| p-values without effect size | p = 0.03 at N = 100 means a 10% edge with a CI from about 0% to 20% | Report hit rate, CI, ES = z/√N, Cohen's h and Bayes factors together |
| Profit as evidence | P&L is dominated by the variance of odds and position sizing | Test the hit rate; treat P&L as secondary |
| Regression to the mean / selection | Starting live trading after a hot streak | Decide the money rule before the data (file 05) |

## 7.3 Testing framework (implemented in `analysis/arv_analysis.py`)

- **Primary test:** exact one-sided binomial, H₀: p = 1/k.
- **Interval:** Clopper–Pearson 95% and Wilson.
- **Effect size:** ES = z/√N (the Ganzfeld convention) and Cohen's h.
- **Bayes factors** (BF₁₀, computed on a grid and checked against closed forms):
  - (a) uniform prior on p;
  - (b) one-sided uniform on (1/k, 1];
  - (c) **skeptical half-normal** on the edge δ = p − 1/k with sd 0.05 (the default; matches the size of the claimed effects);
  - (d) informed normal.
- **Posterior probability of an effect:** P(H₁ | data) = BF·odds / (1 + BF·odds). The default prior odds is **0.01**; this encodes the low prior that Reber and Alcock argue for. With prior odds of 0.01 you need BF ≈ 1,900 for P(H₁) = 0.95. Choose your own prior odds and pre-register it.
- **Rank data:** exact sum-of-ranks test (uses all ranks, not only hits).
- **Continuous scores (CLIP):** randomisation test of the target's score vs. the candidates.
- **Factors:** Fisher exact test per factor with Holm correction, plus logistic regression (exploratory).
- **Trajectory:** cumulative hit rate and BF over trials, exported to CSV, xlsx and PNG.

### 7.3.1 How many trials? (exact binomial, one-sided, 80% power)

| Chance | True hit rate | N (α = 0.05) | N (α = 0.005) |
|---|---|---|---|
| 0.50 (binary) | 0.55 | **620** | 1,167 |
| 0.50 | 0.60 | 158 | 291 |
| 0.333 (3-choice) | 0.383 | 575 | 1,072 |
| 0.333 | 0.433 | 147 | 276 |
| 0.25 (4-choice) | 0.30 | **494** | 928 |
| 0.25 | 0.35 | 129 | 246 |

Minimum detectable hit rate (80% power):

| Design | N = 100 | N = 200 | N = 400 |
|---|---|---|---|
| Binary, α = 0.05 | 0.626 | 0.592 | 0.562 |
| Binary, α = 0.005 | 0.674 | 0.621 | 0.587 |
| 4-choice, α = 0.05 | 0.366 | 0.331 | 0.306 |
| 4-choice, α = 0.005 | 0.417 | 0.361 | 0.329 |
| 3-choice, α = 0.05 | 0.457 | 0.422 | 0.394 |

**Implication:** 100 trials can detect only very large effects: 62.6% binary, 36.6% 4-choice. That is above what Ganzfeld meta-analyses estimate (about 31%). Per trial, a 4-choice design detects the same absolute edge with fewer trials than binary ARV (494 vs 620 for +5 points).

Comparing conditions, as in a factorial design, costs much more. **Per group**, one-sided α = 0.05, 80% power: 0.25 vs 0.30 needs **986**; 0.25 vs 0.35 needs 259; 0.50 vs 0.55 needs 1,233; 0.50 vs 0.60 needs 305. **A solo experimenter cannot detect plausible differences between conditions.** Factor effects are therefore exploratory only.

### 7.3.2 Sequential Bayes design (Schönbrodt et al. 2017 Psychol Methods 22(2):322–339)

Simulated by `sequential`, 2,000 runs. Prior: half-normal sd 0.05 on the edge. Stop for H₁ if BF ≥ 10, for H₀ if BF ≤ lower bound; minimum 50 trials, maximum 400.

| k | Lower bound | True p | Stop for H₁ | Stop for H₀ | Undecided at max | Mean N |
|---|---|---|---|---|---|---|
| 4 | 0.1 | 0.25 (null) | 4.4% | 0% | 95.6% | ≈ 400 |
| 4 | **1/3** | 0.25 (null) | **4.4%** | 58.5% | 37.1% | 269 |
| 4 | 1/3 | 0.30 | 57.5% | 6.05% | 36.5% | — |
| 4 | 1/3 | 0.35 | **98.6%** | <1% | — | **137** |
| 2 | 0.1 (max 600) | 0.50 (null) | 4.25% | — | — | — |
| 2 | 0.1 (max 600) | 0.55 | 64.95% | — | — | — |
| 2 | 0.1 (max 600) | 0.60 | 99.75% | — | — | 166 |

**Design note:** with a narrow skeptical prior, strong evidence *for the null* (BF ≤ 0.1) is almost unreachable within 400 trials. Use a **futility bound of 1/3**.

## 7.4 Money: Kelly, parameter uncertainty and ruin

- The Kelly fraction for net decimal odds b and win probability p is **f\* = (bp − q)/b**.
  - At decimal odds 1.90: break-even p = 0.5263; at p = 0.60, f\* = 0.156.
- **Plugging an *estimated* p into Kelly is reckless.**
  - **Example:** you observe 60/100. The posterior mean is 0.598, the 95% credible interval [0.502, 0.691], and P(p > break-even) = 0.93. Bayes-Kelly with a uniform prior gives f ≈ 0.151.
  - **With a skeptical spike-and-slab prior** (a point mass at chance plus a half-normal sd 0.05):
    - prior odds 1 → P(H₁) = 0.78, f = 0.036;
    - prior odds 0.1 → P(H₁) = 0.26, **f = 0**;
    - prior odds 0.01 → P(H₁) = 0.034, **f = 0**.
  - **Under any reasonably skeptical prior, 60/100 does not justify betting.**
- **Ruin simulation** (200 bets, ruin = bankroll below 20% of start):

| True p | Stake | P(ruin) |
|---|---|---|
| 0.50 (no edge) | Full Kelly at estimated p 0.60 (f = 0.156) | **92.7%** |
| 0.50 | Half Kelly | 50.4% |
| 0.50 | Quarter Kelly | 3.15% |
| 0.526 (break-even) | Full Kelly | 78.2% |
| 0.60 (edge real) | Full Kelly | 15.6% |

This matches what happened in Firefly: Kelly sizing on an apparent 60% edge, when the true rate was about 48%, lost about 93% of the capital.

## 7.5 Worked checks of published records (recomputed)

| Record | Hits/N | Exact p (one-sided) | BF (half-normal sd 0.05) | BF (one-sided uniform) | 95% CI |
|---|---|---|---|---|---|
| Targ et al. 1995 | 6/7 | 0.0625 | 1.50 | 4.41 | — |
| Smith, Laham and Moddel 2014 | 7/7 | 0.0078 | 1.84 | 31.9 | [0.59, 1.0] |
| Müller et al. 2019 | 38/48 | 3.1e-5 (reported 2.3e-5) | 24.7 | 1,756 | [0.65, 0.895] |
| Kolodziejzyk 2012 | 172/285 | 2.8e-4 | 96.2 | 68 | [0.544, 0.661] |
| Firefly 2018 | 85/177 | 0.73 | **0.44** | 0.06 | [0.405, 0.556] |

The skeptical BF for 7/7 is only 1.84: tiny samples cannot provide strong evidence for a *small* edge. The large prior-sensitivity gap between the two BF columns is itself informative.
