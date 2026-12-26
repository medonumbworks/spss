# Final plan (25 combinations, 25 EUR; comparison = 25 random combinations on three slips 10+10+5)
Tickets: final/plan.txt ("slip n1..n7"), 25 slips with ONE combination each, all in ONE draw.
Draw: Sat 26 Dec 2026 and Wed 6 Jan 2027 are treated as EQUAL: 6 Jan leads by 2.0 % on the point estimate of P(>=50,000), the ratio of the two sales forecasts is uncertain by about 6 % (4.1 % per draw), expected net 18.52 and 18.54 EUR. Between equal draws the plan takes 26 Dec (103rd round, pay before 18:30 local), because the state of the pools is known today; if missed, 6 Jan. Avoid 30 Dec.

## Claims for 26 Dec 2026
| quantity | plan | 25 random on 3 slips |
|---|---|---|
| P(>= 50,000 EUR) | 9.4852e-05 | 3.0937e-05 |
| of which second chance ("Druga sansa") 100,000 EUR | 6.6529e-05 | 4.5027e-06 |
| P(7) | 3.71774e-06 | 3.71773e-06 |
| P(6+1) | 2.60242e-05 | 2.60238e-05 |
| P(6+1 and the prize is >= 50,000) | 2.4607e-05 | 2.2717e-05 |
| P(6 or better) | 0.073239 % | 0.073214 % |
| P(5 or better) | 3.024379 % | 2.980879 % |
| P(any prize) | 89.728672 % | 86.69217 % |
| expected losing slips | 23.0624 | 1.5607 |
| expected net from tiers (EUR) | 12.92 | 11.31 |
| expected net from second chance (EUR) | 5.60 | 0.38 |

## Inputs and assumptions
- Sales 131,823 combinations (forecast for a public holiday, 90 % range 122,667-141,662); 1 % of the fund u = 594.5 EUR; tier pools 13u (6), 3u (5+1), 10u (5), 3u (4+1), 14u (4), 7u (3+1); 0+1 fixed 1 EUR; an empty tier 6 falls to 5+1.
- Jackpot 1,000,000 EUR guaranteed; 6+1 pool for 26 Dec = carry 83,610.95 + 10u = 89,556 EUR (minimum 50,000).
- Second chance: one losing slip of all is drawn by its slip number; wheel with 60 fields, 7 pay 100,000 EUR. Other players' losing slips estimated at 40,437 (90 % range about 30,800-53,100). Net value of being drawn 9,820 EUR (other fields taken as 1,000 EUR gross).
- Tax per prize, in bands: 10 % above 100, 15 % above 1,500, 20 % above 4,000, 30 % above 70,000 EUR.
- Other players' choices: popularity model fitted on 300 draws (data/winners.csv); the plan's tickets are less popular than average.

## Draws for the same tickets (weight = probability of the state of the 6+1 pool)
| draw | state | weight | sales | 6+1 pool | losing slips | P(>=50,000) | net tiers | net second chance |
|---|---|---|---|---|---|---|---|---|
| 2026-12-26 | 6+1 not won before | 1.000 | 131823 | 89556 | 40437 | 9.4852e-05 | 12.92 | 5.60 |
| 2026-12-30 | 6+1 not won before | 0.872 | 178985 | 97628 | 54903 | 7.6844e-05 | 13.14 | 4.12 |
| 2026-12-30 | 6+1 won before | 0.128 | 178985 | 50000 | 54903 | 7.6844e-05 | 12.25 | 4.12 |
| 2027-01-02 | 6+1 not won before | 0.724 | 152622 | 104511 | 46817 | 8.7150e-05 | 13.22 | 4.84 |
| 2027-01-02 | 6+1 won before | 0.276 | 152622 | 50000 | 46817 | 8.5575e-05 | 12.21 | 4.84 |
| 2027-01-06 | 6+1 not won before | 0.617 | 129787 | 110364 | 39812 | 9.7271e-05 | 13.29 | 5.69 |
| 2027-01-06 | 6+1 won before | 0.383 | 129787 | 50000 | 39812 | 9.5917e-05 | 12.16 | 5.69 |
| 2M cap phase | 6+1 = 300.000 (assumed) | 1.000 | 160500 | 300000 | 49233 | 8.4389e-05 | 19.27 | 4.60 |

Weighted over both states: 2026-12-26: P(>=50,000) 9.4852e-05, net 18.52 EUR; 2026-12-30: P(>=50,000) 7.6844e-05, net 17.15 EUR; 2027-01-02: P(>=50,000) 8.6715e-05, net 17.78 EUR; 2027-01-06: P(>=50,000) 9.6752e-05, net 18.54 EUR.
