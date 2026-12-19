# Backtest 122 kombinacija iz kombinacije.xlsx

> Prošla izvlačenja ne predviđaju buduća: u svakom izvlačenju svih 188.286.560 ishoda jednako je vjerojatno, bez obzira na to što je ranije izvučeno. Ovaj backtest samo opisuje prošlost, ne utječe na izbor kombinacija i kombinacije nisu mijenjane.

Izvlačenja: **852** (2018-10-13 – 2026-12-16), preskočeno neispravnih redaka: 0, duplikata datuma: 0. Ulog po izvlačenju 122,00 EUR, ukupno 103.944,00 EUR.

| Izvlačenja u kojima je skup imao | Ovaj skup | Očekivano (točno) | Prosjek 20 slučajnih (min–max) |
|---|---:|---:|---:|
| bilo koji dobitak | 852 | 852,00 ± 0,01 (z = 0,01) | 852,0 (852–852) |
| 4+ pogotka | 826 | 823,05 ± 5,29 (z = 0,56) | 760,0 (744–785) |
| 5+ pogodaka | 119 | 124,26 ± 10,30 (z = -0,51) | 120,0 (109–146) |
| 6+ pogodaka | 3 | 3,05 ± 1,74 (z = -0,03) | 3,6 (0–8) |
| 6+1 ili 7 | 0 | 0,12 ± 0,35 (z = -0,35) | 0,2 (0–2) |
| 7 pogodaka | 0 | 0,02 ± 0,12 (z = -0,12) | 0,1 (0–1) |

| Razred | Dobitnih kombinacija | Očekivano (točno) | Prosjek slučajnih |
|---|---:|---:|---:|
| 7 | 0 | 0,02 | 0,1 |
| 6+1 | 0 | 0,11 | 0,1 |
| 6 | 3 | 2,92 | 3,4 |
| 5+1 | 8 | 8,76 | 8,9 |
| 5 | 108 | 113,94 | 116,2 |
| 4+1 | 191 | 189,89 | 188,1 |
| 4 | 1.615 | 1.582,46 | 1.580,0 |
| 3+1 | 1.518 | 1.582,46 | 1.598,5 |
| 0+1 | 4.579 | 4.575,56 | 4.581,4 |
| ukupno | 8.022 | 8.056,12 | 8.076,6 |

Najbolji rezultat: **6** – 3× (2022-03-05 kombinacija 122; 2022-11-30 kombinacija 90; 2024-02-21 kombinacija 94).
Ostali rezultati 5 i bolji: 5+1 – 2018-11-10 (kombinacija 80); 5+1 – 2019-12-21 (kombinacija 70); 5+1 – 2020-11-07 (kombinacija 49); 5+1 – 2021-08-18 (kombinacija 110); 5+1 – 2023-01-28 (kombinacija 21); 5+1 – 2023-08-30 (kombinacija 104); 5+1 – 2025-03-08 (kombinacija 95); 5+1 – 2026-06-06 (kombinacija 113); 5 – 2018-10-27 (kombinacija 85); 5 – 2018-11-17 (kombinacija 32); 5 – 2018-12-22 (kombinacija 41); 5 – 2018-12-29 (kombinacija 49); ....

Novac – stvarne isplate po dobitniku (payouts.csv), samo izvlačenja za koja izvor ima isplate: **297** (2024-01-03 – 2026-12-16). Uloženo 36.234,00 EUR, dobiveno **9.297,16 EUR** (povrat 25,7 %); točno očekivanje za bilo koji skup od 122 kombinacija 11.795,12 EUR (bez razreda koje nitko nije osvojio, pa je to donja granica); prosjek 20 slučajnih skupova 12.028,04 EUR (7.527,74 EUR – 22.412,15 EUR).
Iznos je gornja procjena: u razredima s dijeljenim fondom vaš bi dobitni listić smanjio isplatu po dobitniku.

z = (stvarno − očekivano) / standardna devijacija; izvlačenja su neovisna, pa je broj izvlačenja s događajem binomni. |z| < 2 znači da je rezultat u granicama slučajnosti.
