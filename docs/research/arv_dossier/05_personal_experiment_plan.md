# 05 — Personal experiment plan (scope section 8)

Goal: find out, with honest error rates, whether **you** can produce hit rates above chance in a properly blinded precognitive free-response task. Then, and only if that succeeds and replicates, find out whether the effect transfers to binary ARV on real events. Money comes last, if ever.

## 8.1 Design summary

| Element | Phase 1 (screening) | Phase 2 (confirmatory) | Phase 3 (ARV, paper-trading) |
|---|---|---|---|
| Task | 4-choice precognitive free-response (`rng_precog`). Feedback target drawn by CSPRNG **after** judging | Identical to Phase 1, with fresh pre-registration | Binary ARV (`arv_binary`) on a pre-defined event, e.g. "BTC/EUR daily close at 00:00 UTC on day D+2 is above the close on day D+1" |
| Chance | 25% | 25% | 50% |
| Primary test | Sequential BF (half-normal, sd 0.05); stop at BF ≥ 10 or BF ≤ 1/3; min 50, max 400 | Same rule, new data only | Fixed N = 300 one-sided exact binomial at α = 0.005 **or** the same SBF rule |
| Backup test | Exact binomial at the final N, α = 0.005 | Same | — |
| Expected size | Null: mean 269 trials. If p = 0.35: mean about 137 | — | — |
| Interventions | 2×2×2 factorial (below), exploratory | Only a factor pre-specified from Phase 1, if any | None |
| Money | **None** | **None** | **Paper only**; see the money rule |

Why 4-choice first? It needs fewer trials for the same absolute edge (494 vs 620 for +5 points). The outcome is a perfectly random draw, which removes market structure, base rates and timing ambiguity. A Phase-1 null ends the project cheaply.

## 8.2 Pre-registration (write it and hash it before trial 1)

Upload to OSF (osf.io, free, timestamped) or commit to a git repository and note the commit hash. Include:

1. Hypothesis: H₁, hit rate > 25%. Primary analysis: SBF with a half-normal(0, 0.05) prior on δ; thresholds 10 and 1/3; n_min 50; n_max 400; exact binomial backup at α = 0.005.
2. Trial definition: one session = one trial. Every locked session counts. No passes in Phase 1 (forced ranking).
3. Target pool: file hashes (pool.json), category rules, no reuse within 10 trials.
4. Judge: you, blind, rank-based (the mapping does not exist yet). Secondary judge: CLIP pipeline with fixed model and weights (`ViT-B-32`, `laion2b_s34b_b79k`), with the scoring formula from file 02.
5. Factor randomisation table (seeded, hashed) and the capsule-code key, held by a friend.
6. Exclusions: only technical failure (e.g. a corrupted file), logged before the draw.
7. Exploratory analyses listed: confidence vs hit, factors, sleep, Kp index, time of day.
8. Your prior odds for H₁ (e.g. 0.01) and the money rule (8.7).

## 8.3 Factorial crossover (exploratory)

| Factor | Level 0 | Level 1 | Blinding |
|---|---|---|---|
| Meditation (A) | 10 min neutral reading | 10 min focused-attention meditation (breath counting) | Not blindable; expectancy noted |
| Breathing (B) | 10 min normal breathing | 10 min resonance breathing at 6/min (5 s in / 5 s out; use a pacer app) | Not blindable |
| Caffeine (C) | Placebo capsule (e.g. microcrystalline cellulose) | 100 mg caffeine capsule | **Double-blind:** a friend fills identical opaque capsules labelled with codes; the key stays sealed until the end. Hold habitual caffeine constant and take nothing else in the 6 h before a session |

- **Randomised blocks of 8:** each block contains all 8 combinations in random order (seeded CSPRNG; table hashed in the pre-registration). 400 trials = 50 blocks.
- **Washout:** at most one session per day, so caffeine (half-life about 5 h) washes out with ≥ 24 h between sessions. Do the session 30–45 min after the capsule.
- **Order** within a session: capsule → wait about 30 min (doing A and B in their assigned levels; total 20 min) → session.
- **Analysis:** Fisher exact per factor with Holm correction, plus a logistic model with main effects. Labelled **exploratory**: per-group power for a 25% vs 30% comparison needs 986 trials *per group*, so **only enormous effects are detectable**.
- If any factor shows Holm-p < 0.05 in Phase 1, Phase 2 may fix that factor at its better level (pre-registered). It is *not* tested again as confirmed.

## 8.4 Daily procedure (about 45 minutes)

1. Morning (consistent time); log sleep hours, mood 1–10, resting HR/HRV (optional); look up the day's planned condition in the randomisation table; take the coded capsule.
2. `python analysis/arv_tasker.py new-trial --protocol rng_precog --k 4 --conditions cond_meditation=1,cond_breathing=0,cond_caffeine=<code>` (record the capsule code; decode at the end).
3. Do the A/B conditions; then the 15-min session (template in file 01 §2.4). Rate confidence 0–100.
4. Scan the page → `lock-session T000n scan.jpg notes.txt --confidence 55`; `git commit arv_ledger.jsonl`.
5. `draw T000n` → rank A–D blind → `judge T000n --ranks ... [--scores '{...}']` (CLIP scores, if used, are computed before the feedback is revealed) → commit.
6. `resolve T000n` → look at the feedback image for 1 minute → commit.
7. Weekly: `export --out trials.csv`; `verify`; `arv_analysis.py analyze trials.csv --prior-odds 0.01`. Apply the stopping rule **only at the pre-registered checkpoints** (every trial is fine for SBF; for the frequentist backup, look only at the final N).

## 8.5 Data schema

- CSV columns (the export from `arv_tasker.py` and the input to `arv_analysis.py`): see `analysis/trials_template.csv`. Required: `trial_id, n_candidates, hit, rank_of_feedback_target, pass`. Optional: `scores_json, feedback_label, judge_top_label, cond_*, block_id, confidence, sleep_hours, kp_index`.
- SQLite: `analysis/schema.sql` (tables targets, trials, sessions, judgments, outcomes; view `trials_flat` matches the CSV).
- Excel: `analyze` writes `summary.xlsx` (sheets: overall, factors, trajectory). These open directly in Excel for pivot tables.

## 8.6 Analysis commands

```bash
python analysis/arv_analysis.py selftest                         # verify the maths (15 checks)
python analysis/arv_analysis.py power --chance 0.25 --edges 0.05 0.10 --two-group   # sample sizes
python analysis/arv_analysis.py sequential --k 4 --p1 0.30 0.35 --lower 0.3333 --sims 2000
python analysis/arv_analysis.py simulate --n 240 --k 4 --out sim.csv   # practise the pipeline on fake data
python analysis/arv_analysis.py analyze trials.csv --outdir results --prior-sd 0.05 --prior-odds 0.01
python analysis/arv_analysis.py kelly --p 0.60 --odds 1.90 --hits-obs 60 --n-obs 100
```

The core of `arv_analysis.py` needs only the standard library. numpy speeds up the simulations; pandas with openpyxl writes the xlsx; matplotlib draws the trajectory plot.

## 8.7 Decision rules (fixed in advance)

| Outcome | Action |
|---|---|
| Phase 1: BF ≤ 1/3 (or undecided at 400 with exact p > 0.005) | Stop. Report the null publicly (OSF). The result is informative about *you*, not about psi in general |
| Phase 1: BF ≥ 10 | Phase 2: a fresh pre-registered replication with the same rule. Only Phase 2 counts as confirmatory |
| Phase 2 replicates (BF ≥ 10) | Phase 3: paper-trade binary ARV, N = 300 (or SBF), α = 0.005 |
| **Money rule** | Real money only if **all** hold: (1) Phases 1 and 2 both reached BF ≥ 10; (2) Phase 3 posterior P(p > break-even) ≥ 0.95, with break-even computed after all fees and spread; (3) stake ≤ **quarter-Kelly** from the *skeptical* Bayes-Kelly (`kelly` command); (4) a total risk budget you can lose completely. In simulation, betting on an estimated 60% edge when the true rate is 50% ruins 93% of full-Kelly bettors, 50% of half-Kelly and 3% of quarter-Kelly |
| At any point: a broken ledger hash, or a protocol deviation | Log it; the trial counts as a miss unless pre-registered otherwise |

## 8.8 Threats to validity, and the controls in this plan

| Threat | Control |
|---|---|
| Mapping or target leak | Feedback target drawn only after judging (Phase 1); mapping created only after judging (Phase 3); CSPRNG; hash-chained ledger with external timestamps |
| Selective counting | Every locked session counts; `verify` checks the order of steps |
| Judging bias | Ranking before any link to the outcome exists; CLIP secondary judge |
| Expectancy (factors) | Caffeine double-blind; meditation and breathing not blindable, so treat their results with caution |
| Learning or decline over time | Log the trial index; check the trajectory; blocks balance the factors over time |
| Optional stopping | SBF with simulated error rates; frequentist backup at the final N only |
| Your own bias in interpretation | Prior odds and decision rules pre-registered; publish the null if it comes |
