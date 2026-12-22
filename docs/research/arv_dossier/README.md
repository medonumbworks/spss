# Associative Remote Viewing (ARV): research dossier

Compiled 21–22 December 2026. This is personal research for an adult reader, not medical, legal or financial advice.

## Files

| File | Contents |
|---|---|
| [00_executive_summary.md](00_executive_summary.md) | One-page bottom line and the top-10 rankings |
| [01_protocols_and_techniques.md](01_protocols_and_techniques.md) | History, ARV vs other protocols, protocol design, judging, tools, financial ARV, track records |
| [02_state_and_meditation_methods.md](02_state_and_meditation_methods.md) | Altered states, meditation, breathing, traits, timing and environment, training, neuromodulation, technology and AI |
| [03_supplements_drugs_psychedelics.md](03_supplements_drugs_psychedelics.md) | Safety box, supplements, drugs, psychedelics, harm reduction, Croatian and EU law |
| [04_evidence_and_statistics.md](04_evidence_and_statistics.md) | The strongest pro- and skeptical analyses, statistical traps, testing framework, Kelly and ruin |
| [05_personal_experiment_plan.md](05_personal_experiment_plan.md) | Pre-registered plan, factorial crossover, data schema, decision rules |
| [master_table.csv](master_table.csv) | One row per intervention, with evidence grades, doses, risks and HR/EU legal status |
| [bibliography.md](bibliography.md) | All sources with links and how each was verified |
| [open_questions.md](open_questions.md) | Unresolved issues and what would settle them |
| [analysis/arv_analysis.py](analysis/arv_analysis.py) | Binomial, Bayes factor, rank and randomisation tests, power, sequential design, Kelly. Run `selftest` first |
| [analysis/arv_tasker.py](analysis/arv_tasker.py) | Self-blinding trial manager: hash-chained ledger, mapping created after judging |
| [analysis/schema.sql](analysis/schema.sql), [analysis/trials_template.csv](analysis/trials_template.csv) | SQLite schema and CSV template |

## Evidence grades used throughout

**A** = replicated, pre-registered or meta-analysed with a consistent effect · **B** = at least one decent controlled study, not replicated · **C** = small, exploratory or flawed studies · **D** = anecdote, practitioner lore or theory only · **F** = contradicted by good evidence.

Each claim gets two separate grades: one for psi/ARV and one for general cognition, mood or sleep. A supplement can be B for sleep and D for psi.

## Plan and the sub-questions researched

1. What did SRI, SAIC and Stargate actually find, and what did the 1995 AIR review (Utts vs. Hyman) conclude?
2. Where did ARV come from (Schwartz/Mobius, Puthoff, Harary and Targ), and how did it evolve (Targ et al. 1995, Kolodziejzyk, APP, Firefly)?
3. How does ARV differ from CRV, ERV, SRV and TRV, and from Ganzfeld, forced-choice precognition and presentiment?
4. What is the null hit rate in ARV, and why does random assignment protect it?
5. How should target pools be built: size, distinctness, image vs. object?
6. Which blinding failures are known, such as the Marks and Kammann cues and self-judging?
7. How reliable is ARV judging between raters (Katz et al. 2021; Kruth 2021)?
8. Which judging methods exist: rank, fuzzy-set, rating scale, CLIP or embedding?
9. What is the documented public ARV track record, failures included, with effect sizes?
10. What do meta-analyses say: Ganzfeld (Storm 2010/2020; Tressoldi and Storm 2024), RV (Tressoldi and Katz 2023), dream ESP, presentiment?
11. How did the Bem 2011 replications go (Galak 2012; Transparent Psi 2023; Mühmenthaler 2022)?
12. Experimenter effects: what did the Wiseman and Schlitz studies show?
13. Do pre-registered parapsychology studies succeed less often (the KPU registry)?
14. Which traits and states predict scoring: belief, extraversion, creativity, meditation, emotion, hypnosis?
15. Do geomagnetic activity, local sidereal time (LST), Schumann resonance or shielding have replicated effects?
16. What does binaural-beat, breathing, HRV-biofeedback, tDCS and neurofeedback research show, and is there any psi link?
17. What is the evidence for each supplement on cognition, relaxation and sleep, and does any have psi evidence?
18. What did 1960s–2020s psi studies with psychedelics find, and what do modern microdosing RCTs show?
19. What are the harm-reduction facts: contraindications, interactions, specific dangers?
20. What is the legal status in Croatia, checked against the official drug list (NN 19/2023 as amended) and Ministry of Health orders?
21. What statistical traps exist, and which tests, priors and sequential rules suit a single-person ARV experiment?
22. How many trials are needed to detect a 5- or 10-point edge?
23. How do Kelly sizing and the risk of ruin behave under parameter uncertainty?
24. How can a solo experimenter blind themselves well, and does AI judging help?

## How sources were checked, and the limits

- Web search ran in many rounds. Most journal full texts were **not** retrievable: this session's network allowed only certain hosts, and an attempt to fetch the Psi Encyclopedia, Zeitschrift für Anomalistik and JSE pages failed. Figures therefore come from abstracts and indexed snippets. Where a figure comes only from a secondary summary, it is marked *(secondary)*.
- The Croatian legal status was checked **directly** against the official texts on narodne-novine.nn.hr and zakon.hr: the Popis droga NN 19/2023, the amendment NN 154/2024, the consolidated text through NN 137/2026, and the N₂O order NN 49/2026.
- The analysis script was checked against scipy, with maximum relative error about 3e-12 on 400 random binomial tails. Its Bayes factors match closed forms and numerical quadrature.
- Anything not verifiable is labelled **unverified**. A few general pharmacology facts are given from standard references without being re-checked in this session; they are marked "not re-verified this session" in the bibliography.
