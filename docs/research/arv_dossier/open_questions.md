# Open questions, contradictions and self-audit

## A. Unresolved scientific questions

| Question | What would settle it |
|---|---|
| Is the Ganzfeld/RV meta-analytic effect real, or produced by QRPs and selection? | A large multi-lab pre-registered Ganzfeld or RV study with adversarial collaboration, in the style of Transparent Psi. The 2024 registered-report meta-analysis (ES ≈ 0.08) is a step; the studies it pools were mostly not pre-registered |
| Why do pre-registered psi studies succeed 2–3× less often? | A direct comparison of the same protocols with and without pre-registration |
| Does ARV transfer a lab effect to real events with net profit? | A prospective, pre-registered, independently audited study, after fees. Firefly (null) is the only large one |
| Can automated (CLIP/VLM) judging replace humans in RV? | A published validation: inter-method agreement and hit rates on matched sessions. The IRVA AI-RV project (Damon Abraham) has no published results |
| Do "selected participants" (meditators, creatives) score higher *within* a study? | Within-study randomised comparison, not between-study comparison |
| Do state interventions (breathing, meditation, Ganzfeld) causally raise scores? | Randomised within-subject trials. None was found with adequate power |
| Do confidence ratings predict hits? | Your own data (logged before the draw) |

## B. Contradictions found in the sources

| Topic | Conflict | Treatment here |
|---|---|---|
| Transparent Psi participant count | 2,102 vs 2,115 | Trial count (37,836) and hit rate used; participant N flagged |
| Targ et al. silver study year | 1994 vs 1995 | JSE 9(3) = 1995 used |
| Puthoff 1982/1984 ARV results | 21/30? Profit "$25,000" vs "$250,000" | Marked **unverified** |
| Spottiswoode LST trial counts | 1,468 vs 2,483 | Both noted; the follow-up failure is the key point |
| Juilliard Ganzfeld N | 20 vs 29 | Both noted |
| Müller et al. 2019 p-value | Reported 2.3e-5 vs recomputed exact 3.1e-5 | Probably a different test (normal approximation); both shown |
| Microdosing RCT year | Murphy et al. cited as 2024, published **2023** | 2023 used |
| Danish ashwagandha ban | Cited as 2024; it was **2023** | 2023 used |
| Swann CRV manual | 1985 working paper vs 1986 DIA printing | Both noted |
| Nayak lithium study journal | *J Psychoactive Drugs* vs ***Pharmacopsychiatry*** | Pharmacopsychiatry 54(5):240–245 used |
| Creatine 2024 meta-analysis author | Prokopidis vs **Xu et al.** | Xu et al. 2024 *Front Nutr* used; Prokopidis linked to the 2023 *Nutr Rev* review |
| Kolodziejzyk profit and trade counts | Only secondary sources | Marked *(secondary, unverified)* |

## C. Could not verify

- Full texts behind JSE, *Z Anomalistik*, the Psi Encyclopedia and most journals were not reachable from this session. Their figures come from abstracts and snippets.
- Puthoff 1984 ARV figures; Spottiswoode's California lottery attempt (any publication); the Atwater and Fendley 2021 horse-race outcome; Ed Dames's public prediction record; the Lawrence 1993 primary text; the Wezelman/Bierman cannabis Ganzfeld study; Bierman and Rabeyron 2013 meta-analysis details.
- Croatian status of **piracetam** and **noopept**; EU status of **kava**, **huperzine A** and **Calea**; the Croatian **melatonin** supplement maximum; whether the **2024 N₂O sales-restriction** amendment to the NPS law was adopted; the outcome of the EU Article 8 procedure on **ashwagandha**.
- The Croatian poison-control phone number and the Criminal Code article number (given from memory).
- The Transparent Psi final Bayes factor value (only the "null favoured" conclusion and the hit rates were captured).
- The results of Katz, Akin and Prather 2026 (only the record was seen).

## D. Self-audit checklist

| Check | Status |
|---|---|
| Every numeric claim traced to a search result or a computation in this session | Yes, except items marked M, S or unverified |
| No invented DOIs: only those seen, or deterministic from the article number | Yes. Two from-memory article numbers flagged M |
| Grades given separately for psi and general cognition | Yes (files 02, 03, master_table.csv) |
| Proponent vs skeptic analyses both presented | Yes (file 04 §7.1) |
| Explicit statement that no ARV money method is proven | Yes (files 00 and 04) |
| No synthesis, sourcing or dosing instructions for illegal drugs | Yes. Controlled substances are listed with risks and legal status only; the only dose mentioned is the 10 µg LSD figure as a description of the Murphy 2023 RCT design |
| Croatian legal status checked against primary texts | Yes (drug list and N₂O order) |
| Statistics code verified | `selftest` passed 15/15; cross-checked with scipy (max relative error about 3e-12); BF grid vs quadrature agreement to 6 digits |
| Commands in file 05 run as written | Yes, all six tested |
| Experiment-plan error rates simulated | Yes (sequential BF: 2,000 runs per scenario) |
| Simulator caveat | `simulate` adds a small score bias toward the judge's top label, so the randomisation test on *simulated* scores is not a pure null. This is a known feature of the simulator, not of real data |

## E. Things to decide yourself before trial 1

1. Your prior odds for H₁. The default is 0.01. Pre-register it.
2. Whether a friend can prepare the caffeine and placebo capsules, and hold the key.
3. Whether the CLIP secondary judge is worth the setup (open_clip plus about 600 MB of model weights).
4. Whether to publish the pre-registration publicly on OSF, or keep it private with timestamps.
