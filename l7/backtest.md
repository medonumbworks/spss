# Backtest 22 kombinacija iz kombinacije.xlsx

> Prošla izvlačenja ne predviđaju buduća: u svakom izvlačenju svih 188.286.560 ishoda jednako je vjerojatno, bez obzira na to što je ranije izvučeno. Ovaj backtest samo opisuje prošlost, ne utječe na izbor kombinacija i kombinacije nisu mijenjane.

Izvlačenja: **852** (2018-10-13 – 2026-12-16), preskočeno neispravnih redaka: 0, duplikata datuma: 0. Ulog po izvlačenju 22,00 EUR, ukupno 18.744,00 EUR.

| Izvlačenja u kojima je skup imao | Ovaj skup | Očekivano (točno) | Prosjek 20 slučajnih (min–max) |
|---|---:|---:|---:|
| bilo koji dobitak | 742 | 748,87 ± 9,52 (z = -0,72) | 708,2 (691–728) |
| 4+ pogotka | 319 | 320,53 ± 14,14 (z = -0,11) | 285,5 (258–317) |
| 5+ pogodaka | 22 | 22,68 ± 4,70 (z = -0,14) | 22,1 (15–28) |
| 6+ pogodaka | 1 | 0,55 ± 0,74 (z = 0,61) | 0,6 (0–2) |
| 6+1 ili 7 | 0 | 0,02 ± 0,15 (z = -0,15) | 0,1 (0–1) |
| 7 pogodaka | 0 | 0,00 ± 0,05 (z = -0,05) | 0,0 (0–0) |

| Razred | Dobitnih kombinacija | Očekivano (točno) | Prosjek slučajnih |
|---|---:|---:|---:|
| 7 | 0 | 0,00 | 0,0 |
| 6+1 | 0 | 0,02 | 0,1 |
| 6 | 1 | 0,53 | 0,6 |
| 5+1 | 0 | 1,58 | 1,6 |
| 5 | 21 | 20,55 | 20,3 |
| 4+1 | 33 | 34,24 | 34,7 |
| 4 | 291 | 285,36 | 283,8 |
| 3+1 | 278 | 285,36 | 290,9 |
| 0+1 | 810 | 825,10 | 821,2 |
| ukupno | 1.434 | 1.452,74 | 1.453,0 |

Najbolji rezultat: **6** – 1× (2020-02-01 kombinacija 17).
Ostali rezultati 5 i bolji: 5 – 2019-03-20 (kombinacija 5); 5 – 2019-04-24 (kombinacija 10); 5 – 2019-05-01 (kombinacija 12); 5 – 2019-05-15 (kombinacija 5); 5 – 2019-05-29 (kombinacija 3); 5 – 2020-06-20 (kombinacija 17); 5 – 2020-12-26 (kombinacija 13); 5 – 2021-09-11 (kombinacija 18); 5 – 2021-11-27 (kombinacija 7); 5 – 2021-12-04 (kombinacija 1); 5 – 2022-03-30 (kombinacija 3); 5 – 2022-04-20 (kombinacija 2); ....

Novac – stvarne isplate po dobitniku (payouts.csv), samo izvlačenja za koja izvor ima isplate: **297** (2024-01-03 – 2026-12-16). Uloženo 6.534,00 EUR, dobiveno **1.267,86 EUR** (povrat 19,4 %); točno očekivanje za bilo koji skup od 22 kombinacija 2.126,99 EUR (bez razreda koje nitko nije osvojio, pa je to donja granica); prosjek 20 slučajnih skupova 1.808,17 EUR (1.252,48 EUR – 5.725,72 EUR).
Iznos je gornja procjena: u razredima s dijeljenim fondom vaš bi dobitni listić smanjio isplatu po dobitniku.

z = (stvarno − očekivano) / standardna devijacija; izvlačenja su neovisna, pa je broj izvlačenja s događajem binomni. |z| < 2 znači da je rezultat u granicama slučajnosti.
