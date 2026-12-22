# 01 — Foundations, protocols and track records (scope sections 1 and 2)

Evidence grades: A–F, as defined in the [README](README.md). *(secondary)* means the figure comes from a summary or abstract, not the primary full text.

## 1. Foundations and history

### 1.1 Timeline

| Year | Event | Source / grade |
|---|---|---|
| 1972–1973 | Puthoff and Targ begin RV research at SRI, with Ingo Swann and Pat Price. CIA funding follows | CIA STARGATE collection; Puthoff and Targ 1976 Proc. IEEE 64(3):329–354. Historical fact: A |
| 1974 | Targ and Puthoff, *Nature* 251:602–607, "Information transmission under conditions of sensory shielding" | Peer-reviewed, criticised for cueing: C |
| 1978 | Marks and Kammann, *Nature* 274:680–681: Price/SRI transcripts contained cues (dates, references to earlier trials) that let judges match them without psi | Critique: A as a flaw demonstration |
| 1980 | Tart, Puthoff and Targ, *Nature* 284:191: re-judged the edited transcripts; 7/9 correct | Response: C |
| 1986 | Marks and Scott (Nature, 1986): cues remained in the edited transcripts *(volume and pages not verified this session)* | Critique |
| 1978–1995 | Army and DIA programme names: Gondola Wish, Grill Flame, Center Lane, Sun Streak (1985), Stargate | CIA reading room. Fact: A |
| 1983 | McDonnell, "Analysis and Assessment of Gateway Process" (Army memo; released 2003) | Primary document. Content is theory: D |
| 1985–1986 | Swann's CRV manual (stages I–VI working paper Feb 1985; DIA printing May 1986, introduction by Paul Smith) | Primary document; method is lore: D |
| 1985–1995 | SAIC continuation under Edwin May; fuzzy-set judging (May et al. 1990, J Parapsychol 54) | C |
| 1995 | AIR evaluation (Mumford, Rose and Goslin): the lab effect was statistically significant, but it was not shown to be paranormal, and RV had **no operational intelligence value**. Utts said the effect was real, small to medium, ES ≈ 0.2 (SRI ≈ 0.209 over 770 sessions, SAIC ≈ 0.230 over 445 *(secondary)*). Hyman accepted that the effects were not chance flukes but disputed a paranormal cause and asked for independent replication | Utts 1996 JSE 10:3–30; Hyman 1996 JSE 10:31–58. Programme ended |

### 1.2 Protocol taxonomy

| Protocol | Core idea | Typical scoring | Notes |
|---|---|---|---|
| **CRV** (Coordinate RV, Swann) | Staged, structured note-taking (ideogram → sensory data → dimensionals → sketches → analytic overlay, "AOL", separated) | Judge matches session to target | Training lore, grade D. No controlled comparison of CRV with other methods was found |
| **ERV** (Extended RV) | Lying down, relaxed or hypnagogic state, longer sessions | Same as CRV | D |
| **SRV / HRVG / TRV** | Commercial variants of CRV (Brown's SRV, Dames's TRV, etc.) | Same | D. Public predictions failed, e.g. Brown's 1996 Hale-Bopp "companion" claim. Ed Dames's record: **unverified** |
| **ARV** (Associative RV) | The viewer describes a *photo* to be shown in the future; each possible outcome is randomly linked to one photo | Blind judge ranks the photos; the prediction is the outcome linked to the best-matching photo | Origin generally credited to Stephan Schwartz (Mobius); adapted for binary outcomes by Puthoff and Targ. Grade C for any effect |
| **Ganzfeld** | Receiver in mild sensory homogenisation (red light, white noise); sender views target | Receiver ranks 4 candidates; chance 25% | Most meta-analysed free-response psi paradigm (see file 04) |
| **Forced-choice precognition** | Guess one of k known options | Binary/k hit rate | Effects tiny; Bem paradigm failed pre-registered replication (F) |
| **Presentiment** | Physiological response (skin conductance, pupil, EEG) before random emotional stimuli | Pre-stimulus difference | Mossbridge et al. 2012: ES 0.21 across 26 studies; artefact and expectation-bias objections (C) |

**Why ARV is statistically convenient:** if the outcome-to-image mapping is truly random and unknown to the judge, the chance hit rate is exactly 1/k, whatever the base rates of the outcomes (market drift, favourites in sports). This is the only rigorous part of ARV, and it holds only if the randomisation and blinding are perfect.

## 2. Protocol design

### 2.1 Target pools

| Design choice | Recommendation | Rationale / evidence |
|---|---|---|
| Pool size | At least 200–500 images; reuse an image no sooner than about every 10 trials | Prevents memory and familiarity effects; practitioner consensus (D). The tasker excludes recently used images |
| Distinctness within a set | Candidates from different categories (water / built / organic / mechanical / landscape); differ in colour, gestalt and motion | Discrimination is the bottleneck. With similar images, judging is noise. APP and IRVA guidance (D); consistent with signal-detection logic |
| Target "interestingness" | Emotionally or aesthetically engaging, uncluttered | Mossbridge et al. 2024: target interestingness was associated with accuracy (C) |
| Image vs. physical object | Images are fine; objects are lore (D) | No controlled comparison found |
| Pool vetting | Pre-screen with a fixed embedding model: drop near-duplicates (cosine similarity above about 0.85) | Methodological, not evidence-based. Prevents the "two similar targets" failure |

### 2.2 Blinding: the leakage paths

| Leak | How it happens | Fix |
|---|---|---|
| Mapping known before or while judging | The judge or viewer knows "the beach photo = up" | Create the mapping **after** judging is locked (arv_tasker.py does this) |
| Sensory cues in transcripts | Dates or references to earlier feedback (Marks and Kammann) | Strip metadata; judge only the hashed session file |
| Selective trial inclusion | Dropping "bad" sessions after feedback | Lock and hash each session before the draw; count everything; passes only by a pre-registered rule |
| Feedback contamination | Viewer sees non-target candidates | Show **only** the feedback target after resolution |
| Outcome ambiguity | "Up" defined loosely; ties | Pre-define the instrument, timestamp, data source and tie rule; ties = trial void (pre-registered) |
| Experimenter as judge | Same person as viewer (Kolodziejzyk) | Blind by construction: judge before any mapping exists. Better still, an independent judge or an automated judge |
| Optional stopping and "projects" | Stop when ahead; re-define what counts as a project | Fixed N or a pre-registered sequential rule; see file 04 |

### 2.3 Judging methods

| Method | Description | Reliability evidence | Grade |
|---|---|---|---|
| **Rank order** | Judge ranks the k candidates by match; the top rank is the prediction | Simple, robust; supports the sum-of-ranks test (in arv_analysis.py) | Standard |
| **Rating scale** (e.g. 0–7 SRI scale) | Judge rates session vs. each candidate; predict only if the top rating reaches a threshold (Targ et al. 1995 used ≥ 4 on 0–7) | Allows "pass", the skip decision; it needs a pre-registered threshold | C |
| **Fuzzy-set "figure of merit"** (May et al. 1990) | Target and response coded as membership vectors over descriptors; accuracy × reliability | Agreed with 37 analysts over 6 trials *(secondary)*; labour-intensive | C |
| **Consensus of multiple judges** | Average ranks | Katz et al. 2021: across 86 trials (220 transcripts), judges fully agreed in only **6/86 (6.9%)**; Kruth 2021: one judge was significantly **below** chance (p = 0.02) and live investing lost money. Kruth recommends qualifying judges | B (for "judging is a big error source") |
| **CLIP / embedding similarity** | Encode the sketch image and typed descriptors; cosine similarity to each candidate; rank | Deterministic and blind, and the pipeline can be pre-registered. Validity for RV is **unpublished**: Damon Abraham's IRVA-funded AI-RV project has reported no results. SRI built an "automated RV evaluation procedure" in 1985 (CIA reading room) | D (method sound, validation lacking) |
| **VLM-as-judge** (vision-language model) | Ask a multimodal model to rank | Prompt sensitivity; must fix model version, prompt and temperature 0; run in duplicate | D |

**Recommendation:** use one fixed, pre-registered primary judge (rank-based) and record continuous scores. Run an automated CLIP judge as a pre-registered *secondary* analysis, which gives a second, independent hit series. Calibrate either judge first on 30–50 "practice" sessions where you describe a known image; this measures the judging pipeline separately from psi.

### 2.4 Session template (single viewer)

1. Pre-session log: sleep hours, caffeine (blinded code), mood 1–10, HRV (optional), conditions from the randomisation table.
2. Receive the TRN coordinate (e.g. `8232-7804`) from `arv_tasker.py new-trial`. Write it at the top of the page.
3. Cool-down: the assigned condition (e.g. 10 min of 6/min breathing, meditation, or reading as control).
4. Session, 10–20 min. Rapid first impressions ("ideograms"); sensory words (colours, textures, temperatures, sounds); shapes and dimensions; quick sketches. Label analytical guesses as "AOL" (analytic overlay) and keep them out of judging.
5. Summary line: up to 10 descriptors plus one sketch. Rate confidence 0–100 **before** the draw.
6. Photograph or scan the page → `lock-session` (SHA-256), then commit the ledger.
7. `draw` → judge blind → `judge` (ranks, optional scores). Pass if the score margin is below the pre-registered threshold (binary ARV only).
8. `assign` (ARV) → act or paper-trade → `resolve` → view **only** the feedback image for about 1 minute.

### 2.5 Data capture and tools

| Tool | What it is | Notes |
|---|---|---|
| Applied Precognition Project (APP) | Practitioner group; ran Firefly; IRVA programme since 2024 *(secondary)* | Practitioner; anecdotal claims |
| Remote Viewing Tournament app, ARV Studio, RV Assistant (iPad/Mac), Farsight | Practice and target-pool apps | Useful for practice; do not rely on them for blinding you cannot audit |
| **This dossier's arv_tasker.py** | Local, auditable; mapping created after judging; hash-chained ledger | Recommended for experiments |
| Git commit or OSF upload of the ledger hash | External timestamp | Tamper evidence |

### 2.6 Issues specific to financial, lottery and sports ARV

| Issue | Why it matters |
|---|---|
| **Break-even hit rate** | At decimal odds 1.90 (typical sports spread or binary option after margin), the break-even hit rate is 1/1.90 = **52.6%**. Spot FX or crypto with spread, fees and slippage also needs above 50%. Firefly needed about 55% |
| **Lotteries** | Outcomes are from 10⁶ to 10⁸ possibilities. Binary ARV gives at most 1 bit per trial. Eurojackpot 5/50 + 2/12 has about 1 in 140 million jackpot odds. Even perfect binary trials need about 27 successful bits **in a row**. Expected value is negative (house take roughly 50%). **No lottery ARV success is documented** (Spottiswoode's 17-viewer California lottery attempt: publication **unverified**). Grade F for the economics, D for the claim |
| **Sports** | Odds already reflect information. ARV can only add information beyond the market, which needs a **calibrated** edge above the margin. Atwater and Fendley 2021 horse-race study (129 sessions, 279 predictions): **outcome unverified** |
| **Markets** | Near-efficient; ±50% base rate per day; volatility clustering. Müller et al. 2019 reported that session quality varied with index volatility *(secondary)* |
| **Time window** | The event must resolve **after** the session lock and judging; define the outcome-reading time to the minute |
| **Multiplicity** | Several viewers, judges, instruments and "projects" mean many forks. Pre-register one primary outcome |

### 2.7 Documented ARV track records, failures included

Recomputed by `arv_analysis.py` from the reported counts. BF_hn = Bayes factor with a half-normal prior on the edge, sd = 0.05 (skeptical). BF_1s = one-sided uniform prior. CP = Clopper–Pearson 95% CI.

| Study | Design | Result | Recomputed stats | Grade / caveat |
|---|---|---|---|---|
| Harary and Targ 1982 (silver futures) | Binary ARV, 9 trials | 9/9 correct; reportedly about $120,000 profit (WSJ, via JSE) *(secondary)* | p = 0.002 (exact one-sided); n tiny | **Follow-up next year failed** its first two trials and was stopped. C |
| Puthoff 1984 (pub. of 1982 work) | 30 ARV trials, 7 novice viewers | Secondary accounts conflict (e.g. 21/30; profits of either "$25,000" or "$250,000") | — | **Unverified** |
| Targ, Katra, Brown and Wiegand 1995, JSE 9(3) | Error-detecting protocol, silver; trade only if judged ≥ 4/7 | 2 passes; 6/7 trades correct | p = 0.0625; BF_hn = 1.50; BF_1s = 4.41 | C. Publication year cited as 1994 in some sources |
| **Kolodziejzyk 2012**, J Parapsychol 76(2):349–368 | 13 years (1998–2011); 5,677 trials aggregated into 285 "project" questions; one person was viewer, judge and investor | 172/285 = 60.3%, z = 3.49; reportedly 181 trades, 60% profitable, $146,587 *(secondary, unverified)* | p = 2.8 × 10⁻⁴; BF_hn = 96; BF_1s = 68; CP [0.544, 0.661] | **C**: single operator, self-judged, flexible "project" aggregation, not pre-registered, no independent audit |
| **Smith, Laham and Moddel 2014**, JSE 28(1):7–16 | 10 inexperienced viewers, DJIA, options | 7/7 correct, p < 0.01 | p = 0.0078; BF_hn = 1.84; BF_1s = 31.9; CP [0.59, 1.0] | C. Later attempts **did not maintain** success *(secondary)*. Note how the skeptical BF is weak (1.84) even at 7/7 |
| **Katz, Grgić and Fendley 2018**, JSE 32(1):21–54 (Project Firefly, APP) | More than 60 viewers, 177 FOREX predictions over 14 months, real money with Kelly sizing | **48% hit rate** (85/177); needed about 55% | p = 0.73; BF_hn = 0.44 (favours null); CP [0.405, 0.556] | **B as a prospective negative.** US$56,300 invested by 62 members → $4,114 left (Dec 2015). APP had previously self-reported 62% (2014) and 60% over 259 trials |
| Müller, Müller and Wittmann 2019, Z. Anomalistik 19:326–346 | 48 binary DAX trials | 38/48 (79%); reported p = 2.3 × 10⁻⁵ *(secondary)* | Recomputed exact one-sided p = 3.1 × 10⁻⁵; BF_hn = 24.7; CP [0.65, 0.895] | C: small, single team, no independent replication found |
| Kruth 2021, JSE 35(1):13–25 | 3 viewers, weekly, live investing | One judge significantly below chance (p = 0.02); **money lost** | — | C (negative) |
| Bierman and Rabeyron 2013 (PA convention) | Automated ARV with casino roulette; plus a review of 17 ARV studies averaging a 65.5% scoring rate | Conference; review included selected successes | — | C/D: selection bias |
| Tressoldi and Katz 2023, JSE 37(3):467–489, doi:10.31275/20232931 | Meta-analysis of 36 RV studies 1974–2022 (not ARV-specific) | ES = 0.34 (95% CI 0.22–0.45) after excluding outliers; no publication bias detected; minimal decline | — | C/B: proponent authors (Katz is IRVA/APP-affiliated); heterogeneous designs; not pre-registered studies |

**Pattern across the record:** short, spectacular runs (7/7, 9/9) followed by failures to continue. Long series that are positive are self-judged (Kolodziejzyk). The **single large prospective, multi-viewer, real-money test (Firefly) was at chance and lost about 93% of capital.** This is the decline and regression to the mean expected if early results are selected noise. It is also what the "capricious psi" view (Kennedy 2003, J Parapsychol 67:53–74) describes, and that view makes the effect practically unusable even if real.
