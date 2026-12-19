# Backtest 122 kombinacija iz kombinacije.xlsx

> Prošla izvlačenja ne predviđaju buduća: u svakom izvlačenju svih 188.286.560 ishoda jednako je vjerojatno, bez obzira na to što je ranije izvučeno. Ovaj backtest samo opisuje prošlost, ne utječe na izbor kombinacija i kombinacije nisu mijenjane.

Izvlačenja: **852** (2018-10-13 – 2026-12-16), preskočeno neispravnih redaka: 0, duplikata datuma: 0. Ulog po izvlačenju 122,00 EUR, ukupno 103.944,00 EUR.

| Izvlačenja u kojima je skup imao | Ovaj skup | Očekivano (točno) | Prosjek 20 slučajnih (min–max) |
|---|---:|---:|---:|
| bilo koji dobitak | 852 | 852,00 ± 0,04 (z = 0,04) | 852,0 (852–852) |
| 4+ pogotka | 810 | 806,58 ± 6,56 (z = 0,52) | 763,6 (739–785) |
| 5+ pogodaka | 129 | 123,42 ± 10,27 (z = 0,54) | 116,5 (99–127) |
| 6+ pogodaka | 2 | 3,05 ± 1,74 (z = -0,60) | 2,7 (0–6) |
| 6+1 ili 7 | 0 | 0,12 ± 0,35 (z = -0,35) | 0,1 (0–1) |
| 7 pogodaka | 0 | 0,02 ± 0,12 (z = -0,12) | 0,0 (0–0) |

| Razred | Dobitnih kombinacija | Očekivano (točno) | Prosjek slučajnih |
|---|---:|---:|---:|
| 7 | 0 | 0,02 | 0,0 |
| 6+1 | 0 | 0,11 | 0,1 |
| 6 | 2 | 2,92 | 2,6 |
| 5+1 | 6 | 8,76 | 8,2 |
| 5 | 126 | 113,94 | 114,2 |
| 4+1 | 186 | 189,89 | 187,4 |
| 4 | 1.608 | 1.582,46 | 1.581,3 |
| 3+1 | 1.587 | 1.582,46 | 1.586,6 |
| 0+1 | 4.568 | 4.575,56 | 4.581,5 |
| ukupno | 8.083 | 8.056,12 | 8.061,7 |

Najbolji rezultat: **6** – 2× (2022-06-01 kombinacija 94; 2023-08-30 kombinacija 89).
Ostali rezultati 5 i bolji: 5+1 – 2020-06-17 (kombinacija 67); 5+1 – 2022-11-26 (kombinacija 12); 5+1 – 2023-06-28 (kombinacija 29); 5+1 – 2023-11-25 (kombinacija 112); 5+1 – 2026-07-04 (kombinacija 119); 5+1 – 2026-11-25 (kombinacija 84); 5 – 2018-12-26 (kombinacija 17); 5 – 2019-01-02 (kombinacija 46); 5 – 2019-02-02 (kombinacija 113); 5 – 2019-04-13 (kombinacija 63); 5 – 2019-04-20 (kombinacija 24); 5 – 2019-05-01 (kombinacija 107); ....

Novac – stvarne isplate po dobitniku (payouts.csv), samo izvlačenja za koja izvor ima isplate: **297** (2024-01-03 – 2026-12-16). Uloženo 36.234,00 EUR, dobiveno **8.731,47 EUR** (povrat 24,1 %); točno očekivanje za bilo koji skup od 122 kombinacija 11.795,12 EUR (bez razreda koje nitko nije osvojio, pa je to donja granica); prosjek 20 slučajnih skupova 11.487,59 EUR (6.849,73 EUR – 17.505,90 EUR).
Iznos je gornja procjena: u razredima s dijeljenim fondom vaš bi dobitni listić smanjio isplatu po dobitniku.

z = (stvarno − očekivano) / standardna devijacija; izvlačenja su neovisna, pa je broj izvlačenja s događajem binomni. |z| < 2 znači da je rezultat u granicama slučajnosti.
