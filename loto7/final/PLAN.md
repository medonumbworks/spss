# Final plan (user changed the request to 40 combinations, 40 EUR; comparison = 40 random combinations on four slips of ten)
Tickets: final/plan.txt ("slip n1..n7"), 40 slips with ONE combination each, all in ONE draw.
Draw: Sat 26 Dec 2026 and Wed 6 Jan 2027 are treated as EQUAL: 6 Jan leads by 2.3 % on the point estimate of P(>=50,000), the ratio of the two sales forecasts is uncertain by about 6 % (4.1 % per draw), and the expected net is the same (28.73 and 28.77 EUR). Between equal draws the plan takes 26 Dec (103rd round, pay before 18:30 local), because the state of the pools is known today; if missed, 6 Jan. Avoid 30 Dec.

## Claims for 26 Dec 2026
| quantity | plan | 40 random on 4 slips |
|---|---|---|
| P(>= 50,000 EUR) | 1.5100e-04 | 4.745e-05 |
| of which second chance ("Druga sansa") 100,000 EUR | 1.0640e-04 | 5.151e-06 |
| P(7) | 5.9484e-06 | 5.9484e-06 |
| P(6+1) | 4.16387e-05 | 4.16378e-05 |
| P(6+1 and the prize is >= 50,000) | 3.8657e-05 | 3.635e-05 |
| P(6 or better) | 0.117183 % | 0.117116 % |
| P(5 or better) | 4.839007 % | 4.726584 % |
| P(any prize) | 97.943980 % | 96.03200 % |
| expected net from tiers (EUR) | 19.77 | 18.09 |
| expected net from second chance (EUR) | 8.96 | 0.43 |

## Inputs and assumptions
- Sales 131,823 combinations (forecast for a public holiday, 90 % range 122,667-141,662); 1 % of the fund u = 594.5 EUR; tier pools 13u (6), 3u (5+1), 10u (5), 3u (4+1), 14u (4), 7u (3+1); 0+1 fixed 1 EUR; an empty tier 6 falls to 5+1.
- Jackpot 1,000,000 EUR guaranteed; 6+1 pool for 26 Dec = carry 83,610.95 + 10u = 89,556 EUR (minimum 50,000).
- Second chance: one losing slip of all is drawn by its slip number; wheel with 60 fields, 7 pay 100,000 EUR. Other players' losing slips estimated at 40,437 (90 % range about 30,800-53,100). Net value of being drawn 9,820 EUR (other fields taken as 1,000 EUR gross).
- Tax per prize, in bands: 10 % above 100, 15 % above 1,500, 20 % above 4,000, 30 % above 70,000 EUR.
- Other players' choices: popularity model fitted on 300 draws (data/winners.csv); the plan's tickets are less popular than average, therefore the higher P(6+1 prize >= 50,000) and net value.

## Other draws for the same 40 tickets (weight = probability of the state of the 6+1 pool)
| draw | state | weight | sales | 6+1 pool | losing slips | P(>=50,000) | net tiers | net second chance |
|---|---|---|---|---|---|---|---|---|
| 2026-12-26 | 6+1 not won before | 1.000 | 131823 | 89556 | 40437 | 1.5100e-04 | 19.77 | 8.96 |
| 2026-12-30 | 6+1 not won before | 0.872 | 178985 | 97628 | 54903 | 1.2198e-04 | 20.05 | 6.60 |
| 2026-12-30 | 6+1 won before | 0.128 | 178985 | 50000 | 54903 | 1.2198e-04 | 18.65 | 6.60 |
| 2027-01-02 | 6+1 not won before | 0.724 | 152622 | 104511 | 46817 | 1.3934e-04 | 20.22 | 7.74 |
| 2027-01-02 | 6+1 won before | 0.276 | 152622 | 50000 | 46817 | 1.3606e-04 | 18.61 | 7.74 |
| 2027-01-06 | 6+1 not won before | 0.617 | 129787 | 110364 | 39812 | 1.5554e-04 | 20.36 | 9.10 |
| 2027-01-06 | 6+1 won before | 0.383 | 129787 | 50000 | 39812 | 1.5271e-04 | 18.57 | 9.10 |
| 2M cap phase | 6+1 = 300.000 (assumed) | 1.000 | 160500 | 300000 | 49233 | 1.3499e-04 | 29.83 | 7.36 |

Weighted over both states: 2026-12-26: P(>=50,000) 1.5100e-04, net 28.73 EUR; 2026-12-30: P(>=50,000) 1.2198e-04, net 26.47 EUR; 2027-01-02: P(>=50,000) 1.3843e-04, net 27.51 EUR; 2027-01-06: P(>=50,000) 1.5446e-04, net 28.77 EUR.
