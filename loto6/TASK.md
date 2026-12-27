document:
# Goal
I will play 20 single combinations in Loto 6, the Croatian lottery game run by Hrvatska lutrija: 6 numbers from 1 to 45, one bonus number from the remaining 39, 0.25 EUR per combination, draws on Thursday and Sunday. Find the plan that gives me the best prospect of a large win, and show with exact numbers how much better it is than 20 random combinations. I will act on the result without checking it, so correctness matters more than speed. Be ambitious. There is no time limit.

I set no rules for the combinations: consecutive numbers, uneven spacing and any mix of low and high numbers are allowed if the evidence supports them. I give no starting combinations on purpose, so that nothing anchors your search.

# What "best" means
A plan covers which draw to play, which 20 combinations, and whether an optional side bet on the same slip is worth adding. Rank plans by these criteria in order, using a lower one only to separate plans that are equal on those above it.
1. The probability of winning at least 100,000 EUR before tax in one draw; then the net size of that win.
2. The probability of at least one 5+1, one 5 and one 4.
3. The expected net amount when I do win, including how many other players, and how many of my own combinations, share the same prize pool.
4. The probability of any prize.
Compare plans at equal cost, and show side bets separately so that I can decline them. If you can show that another definition serves a player who wants the largest win better, report both.

# Leads from earlier research
These are leads to verify, not facts. Drop what fails.
- Tiers: 6, 5+1, 5, 4, 3. Below 5+1 the bonus number does not matter. Prizes are pools shared by the winners. Published payouts fit a 7:3:5 split between tiers 3, 4 and 5. About 170,000 to 190,000 combinations are sold per draw.
- The jackpot is guaranteed at 150,000 EUR. Its own pool restarted after the win on 1 November 2026 and grows by only about 4,100 EUR per draw, so the guarantee should hold for months and waiting a few draws gains nothing. Expected value breaks even only near 1.26 million EUR before tax.
- The 5+1 pool seems to have a floor of 7,000 EUR and paid 23,065.20 EUR on 10 December 2026.
- With fair draws, 20 different combinations hit the jackpot with probability 20/8,145,060, whatever the method. The chance of at least one 5+1 or better is at most 1 in 58,179, of 5 or better 0.0577 percent, and of 4 or better 2.7870 percent. All these limits are reached when no two combinations share more than 1 number, so criterion 2 has a known optimum.
- A quick search found 20 such combinations using only 29 of the 45 numbers. That leaves room to avoid popular numbers at no cost to criteria 1 and 2, but it lowers the chance of a 3. My best result for at least one 3 or better was 42.60 percent, against 37.7 percent for random sets.
- Joker is an optional six-digit side bet, 1 EUR per number, read from the last digit. Reported prizes since March 2026: 2, 10, 80, 800, 8,000 and at least 100,000 EUR. If true, one euro on Joker has about twice the chance of a six-figure prize that one euro on Loto 6 has.
- "Druga šansa", the second-chance draw, reportedly belongs to Loto 7 only, so splitting slips should not matter here.
- Players over-buy low numbers, 7, evenly spread combinations, patterns on the slip and past winning sets, so those pay less when they win. This hardly changes the jackpot but matters for 5, 4 and 3.
- Hot, cold, overdue and shape rules showed no effect in a backtest on 905 draws from 2018 to 2026, and number frequencies were consistent with a fair draw.
- Winnings above 100 EUR are taxed at 10 to 30 percent in bands (Narodne novine 72/2025).

# Research
Cover every scientifically valid approach, at least these: combinatorial designs and packings, including projective planes and other Steiner systems; exact, symmetry-based, integer-programming and metaheuristic search; pari-mutuel theory and number popularity; tests for physical bias; decision theory and jackpot timing; side bets and other features of the rules. Open each source before you cite it, and log the link, date and value of every outside number. Keep what measurably improves the ranking above. For anything dropped, record the reason in one line.

Find the jackpot and the 5+1 pool for the next draw. For number popularity, collect winners and payouts per tier for at least 60 recent draws, for example from https://www.lotteryextreme.com/croatia/loto6-rezultati(YYYY-MM-DD). Past draws are listed by year on lotostatistika.com.hr. Fit a model with uncertainty, test it on draws not used for fitting, and shrink hard, because such estimates are unstable. Use popularity only where it costs nothing on criteria 1 and 2.

If a site blocks automated access, do not work around it. Use other sources, mark the point as unverified, and show whether the recommendation would change if it were wrong.

# Computation
Choose the methods yourself and compare several serious ones on the same measure.
- Build and test the evaluator before you optimise. It must count all 8,145,060 draws and all 39 possible bonus numbers exactly, without sampling.
- Test it on values that can be derived by hand. One combination wins tiers 6, 5+1, 5, 4 and 3 in 1, 6, 228, 11,115 and 182,780 draws, averaged over the bonus number. For any 20 combinations, the number of combination-draw pairs with exactly k hits is 20 times the single-combination count.
- Test the optimiser on a tiny lottery where every possible ticket set can be tried.
- Compute the final figures twice: in C by going through every draw, and in Python by a different method with no shared code. Compare whole numbers. If they differ, find the cause; do not loosen the test.
- Break exact ties with a cryptographic random generator, so that I do not end up with the same set as others who use this method.

# Working rules
Save this request as TASK.md and reread it after any context compaction. Keep notes.md for decisions and failed ideas, and results.json for every run with its settings, seed and score. Run long searches in the background and make them restartable. I am not watching, so do not stop to ask; make a sensible assumption and list it. You may read public web pages, install packages, compile and run code, and use all cores. Do not log in anywhere, create accounts, contact anyone or buy anything.

# Finish
Stop searching when you have a proof, when you are within a stated distance of a proven upper limit, or when three different methods with new starting points no longer improve the result. Say which applied, and call something optimal only with a proof. Then give a fresh subagent only this task, the final plan and the sources. It computes its own figures first, and then lists only errors that change a number or a conclusion. Fix them and repeat, for at most three rounds.

Every figure in the report must come from a command output or a source opened in this session. Label statements as proven, computed, estimated or assumed. If an approach brings nothing, or part of my request cannot be done, say so plainly.

# Report, in Croatian
1. The 20 combinations in a plain block, and how to fill in the slip.
2. One table that compares the plan with 20 random combinations: the chance of at least 100,000 EUR, of 6, 5+1 or better, 5 or better, 4 or better and any prize, and the expected net return on 5 EUR. Add rows for the plan with one and two Joker numbers.
3. Which draw to play: the next one, or a jackpot level worth waiting for.
4. What each approach contributed, including those that contributed nothing.
5. The checks with their output, the limits, and what I should confirm with Hrvatska lutrija before paying.
