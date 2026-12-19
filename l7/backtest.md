# Backtest 75 kombinacija iz kombinacije.xlsx

> Prošla izvlačenja ne predviđaju buduća: u svakom izvlačenju svih 188.286.560 ishoda jednako je vjerojatno, bez obzira na to što je ranije izvučeno. Ovaj backtest samo opisuje prošlost, ne utječe na izbor kombinacija i kombinacije nisu mijenjane.

Izvlačenja: **852** (2018-10-13 – 2026-12-16), preskočeno neispravnih redaka: 0, duplikata datuma: 0. Ulog po izvlačenju 75,00 EUR, ukupno 63.900,00 EUR.

| Izvlačenja u kojima je skup imao | Ovaj skup | Očekivano (točno) | Prosjek 20 slučajnih (min–max) |
|---|---:|---:|---:|
| bilo koji dobitak | 852 | 851,72 ± 0,53 (z = 0,53) | 849,6 (846–852) |
| 4+ pogotka | 718 | 710,82 ± 10,85 (z = 0,66) | 636,8 (593–671) |
| 5+ pogodaka | 72 | 76,99 ± 8,37 (z = -0,60) | 76,1 (67–92) |
| 6+ pogodaka | 0 | 1,87 ± 1,37 (z = -1,37) | 2,0 (0–5) |
| 6+1 ili 7 | 0 | 0,08 ± 0,28 (z = -0,28) | 0,2 (0–2) |
| 7 pogodaka | 0 | 0,01 ± 0,10 (z = -0,10) | 0,1 (0–1) |

| Razred | Dobitnih kombinacija | Očekivano (točno) | Prosjek slučajnih |
|---|---:|---:|---:|
| 7 | 0 | 0,01 | 0,1 |
| 6+1 | 0 | 0,07 | 0,1 |
| 6 | 0 | 1,80 | 1,9 |
| 5+1 | 5 | 5,39 | 5,1 |
| 5 | 67 | 70,04 | 72,9 |
| 4+1 | 137 | 116,74 | 120,1 |
| 4 | 968 | 972,82 | 960,4 |
| 3+1 | 979 | 972,82 | 971,8 |
| 0+1 | 2.829 | 2.812,85 | 2.795,3 |
| ukupno | 4.985 | 4.952,53 | 4.927,5 |

Najbolji rezultat: **5+1** – 5× (2020-07-29 kombinacija 26; 2020-10-28 kombinacija 30; 2022-09-24 kombinacija 70; 2025-04-09 kombinacija 6; 2026-02-18 kombinacija 34).
Ostali rezultati 5 i bolji: 5 – 2018-11-10 (kombinacija 57); 5 – 2019-01-09 (kombinacija 64); 5 – 2019-03-13 (kombinacija 49); 5 – 2019-04-24 (kombinacija 19); 5 – 2019-05-18 (kombinacija 65); 5 – 2019-07-20 (kombinacija 66); 5 – 2019-08-10 (kombinacija 56); 5 – 2019-08-17 (kombinacija 50); 5 – 2019-08-21 (kombinacija 25); 5 – 2019-10-23 (kombinacija 10); 5 – 2019-12-14 (kombinacija 2); 5 – 2020-02-08 (kombinacija 28); ....

Novac – stvarne isplate po dobitniku (payouts.csv), samo izvlačenja za koja izvor ima isplate: **297** (2024-01-03 – 2026-12-16). Uloženo 22.275,00 EUR, dobiveno **4.952,33 EUR** (povrat 22,2 %); točno očekivanje za bilo koji skup od 75 kombinacija 7.251,10 EUR (bez razreda koje nitko nije osvojio, pa je to donja granica); prosjek 20 slučajnih skupova 6.944,74 EUR (4.526,81 EUR – 14.418,39 EUR).
Iznos je gornja procjena: u razredima s dijeljenim fondom vaš bi dobitni listić smanjio isplatu po dobitniku.

z = (stvarno − očekivano) / standardna devijacija; izvlačenja su neovisna, pa je broj izvlačenja s događajem binomni. |z| < 2 znači da je rezultat u granicama slučajnosti.
