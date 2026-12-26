# Goal
I will play 30 single combinations in Loto 7, the Croatian lottery game run by Hrvatska lutrija: 7 numbers from 1 to 35, one bonus number from the remaining 28, 1 EUR per combination, draws on Wednesday and Saturday. Find the plan that gives me the best prospect of a large win, and show with exact numbers how much better it is than 30 random combinations. I will act on the result without checking it, so correctness matters more than speed. Be ambitious. There is no time limit.

I set no rules for the combinations: consecutive numbers, uneven spacing and any mix of low and high numbers are allowed if the evidence supports them. I give no starting combinations on purpose, so that nothing anchors your search.

# What "best" means
A plan has three parts: which draw to play, how the 30 combinations are split into slips, and which 30 combinations. Rank plans by these criteria in order, using a lower one only to separate plans that are equal on those above it.
1. The probability of winning at least 50,000 EUR before tax in one draw, through any channel the rules offer; then the net size of that win.
2. The probability of at least one 6, 5+1 and 5.
3. The expected net amount when I do win, including how many other players, and how many of my own combinations, share the same prize pool.
4. The probability of any prize.
If you can show that another definition serves a player who wants the largest win better, report both.

# Leads from earlier research
These are leads to verify, not facts. Drop what fails.
- Tiers: 7, 6+1, 6, 5+1, 5, 4+1, 4, 3+1, 0+1. Three hits alone pay nothing. 0+1 pays a fixed 1 EUR; the other tiers are pools shared by the winners. Published payouts fit a split of 40/10/13/3/10/3/14/7 percent from 7 down to 3+1.
- The jackpot restarts at 1,000,000 EUR and seems capped at 2,000,000 EUR, after which the excess goes to 6+1. The 6+1 pool also rolls over and starts at 50,000 EUR. About 154,000 combinations are sold per draw.
- "Druga šansa" (second chance): secondary sources say that one non-winning slip per draw is picked by its slip number, not per combination, and its owner takes 150 EUR or spins a wheel where 7 of 60 fields pay 100,000 EUR. If true, 30 slips with one combination each give about 20 times more entries than 3 slips with ten, at the same cost. That would move criterion 1 more than any choice of numbers.
- With fair draws, 30 different combinations hit the jackpot with probability 30/6,724,520, whatever the method. The chance of at least one result of 5 or better is at most 3.6293 percent, and of 6 or better at most 0.0879 percent. Both limits are reached when no two combinations share more than 2 numbers.
- Players over-buy 7, low numbers, evenly spread combinations, patterns on the slip and past winning sets, so those pay less when they win. Here this hardly changes the jackpot but matters from tier 6 down.
- 855 draws since October 2018 passed a corrected uniformity test. Hot, cold, overdue, Markov and machine-learning picks did not beat chance out of sample. One anomaly is unexplained: consecutive draws shared three or more numbers in 68 of 854 cases, against 107 expected, and a check on Loto 6/45 was mixed. Unless it survives your own test, use it only as a free tie-breaker.
- Winnings above 100 EUR are taxed at 10 to 30 percent in bands (Narodne novine 72/2025).

# Research
Cover every scientifically valid approach, at least these: combinatorial designs and packings; exact, symmetry-based, integer-programming and metaheuristic search; pari-mutuel theory and number popularity; tests for physical bias; decision theory and jackpot timing; side draws and other features of the rules. Open each source before you cite it, and log the link, date and value of every outside number. Keep what measurably improves the ranking above. For anything dropped, record the reason in one line.

Find the jackpot and the 6+1 pool for the next draw. For number popularity, collect winners and payouts per tier for at least 60 recent draws (for example the per-draw pages on lotteryextreme.com; lotostatistika.com.hr lists all draws since 2018, where round 105/2022 duplicates round 1/2022). Fit a model with uncertainty, test it on draws not used for fitting, and shrink hard: my own estimates shifted noticeably between 20 and 35 draws. Use popularity only where it costs nothing on criteria 1 and 2.

If a site blocks automated access, do not work around it. Use other sources, mark the point as unverified, and show whether the recommendation would change if it were wrong.

# Computation
Choose the methods yourself and compare several serious ones on the same measure.
- Build and test the evaluator before you optimise. It must count all 6,724,520 draws and all 28 possible bonus numbers exactly, without sampling.
- Test it on values that can be derived by hand. One combination wins the nine tiers, in the order above, in 1, 7, 189, 567, 7,371, 12,285, 102,375, 102,375 and 296,010 draws, averaged over the bonus number. For any 30 combinations, the number of combination-draw pairs with exactly k hits is 30 times the single-combination count.
- Test the optimiser on a tiny lottery where every possible ticket set can be tried.
- Compute the final figures twice: in C by going through every draw, and in Python by a different method with no shared code. Compare whole numbers. If they differ, find the cause; do not loosen the test.
- Break exact ties with a cryptographic random generator, so that I do not end up with the same set as others who use this method.

# Working rules
Save this request as TASK.md and reread it after any context compaction. Keep notes.md for decisions and failed ideas, and results.json for every run with its settings, seed and score. Run long searches in the background and make them restartable. I am not watching, so do not stop to ask; make a sensible assumption and list it. You may read public web pages, install packages, compile and run code, and use all cores. Do not log in anywhere, create accounts, contact anyone or buy anything.

# Finish
Stop searching when you have a proof, when you are within a stated distance of a proven upper limit, or when three different methods with new starting points no longer improve the result. Say which applied, and call something optimal only with a proof. Then give a fresh subagent only this task, the final plan and the sources. It computes its own figures first, and then lists only errors that change a number or a conclusion. Fix them and repeat, for at most three rounds.

Every figure in the report must come from a command output or a source opened in this session. Label statements as proven, computed, estimated or assumed. If an approach brings nothing, or part of my request cannot be done, say so plainly.

# Report, in Croatian
1. The 30 combinations in a plain block, and how to fill in the slips.
2. One table that compares the plan with 30 random combinations on three slips: the chance of at least 50,000 EUR, of 7, 6+1, 6 or better, 5 or better and any prize, and the expected net return on 30 EUR.
3. Which draw to play: the next one, or a jackpot level worth waiting for.
4. What each approach contributed, including those that contributed nothing.
5. The checks with their output, the limits, and what I should confirm with Hrvatska lutrija before paying.

# Ispravak korisnika (26.12.2026., oko 11:18 UTC)
Ispravak prvotnog prompta. Želim 40 kombinacija. Imaš pola sata da dovršis sve.
(Vrijedi umjesto 30 kombinacija svugdje gore; usporedba: 40 slučajnih kombinacija na četiri listića po deset.)

# Drugi ispravak korisnika (26.12.2026., 12:13 UTC)
Ispravak, zelim ipak ukupno 25 kombinacija. Jos nista nije odigrano.
(Vrijedi umjesto 30 i 40; usporedba: 25 slučajnih kombinacija na tri listića, 10 + 10 + 5.)

# Treći zahtjev korisnika (14:19 UTC)
Ovih 25 je odigrano. Daj mi jos 3 s ciljem max dobitka.

# Četvrti zahtjev korisnika (15:58 UTC, 16:58 po lokalnom vremenu)
To je odigrano. Imas sat vremena da mi istrazis za dati s obzirom na odigrano jos 4 dodatne jednostavne kombinacije, a koje bi mogle upasti u vrstu dobitka 3, dobitak 6.
(Odigrano je dakle 28 kombinacija iz final/plan_28.txt. Tražene su 4 nove pojedinačne kombinacije; cilj: vrsta 3 = šestica bez dopunskog broja. Rok: 16:58 UTC, uplata do 17:30 UTC.)
