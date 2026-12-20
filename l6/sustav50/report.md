# Loto 6 – 50 punih sustava od 7 brojeva (350 kombinacija) + 10 Joker brojeva, izvlačenje u nedjelju 20.12.2026

Generirano 20.12.2026. 06:52 · ulog 87,50 EUR = 50 × 7 × 0,25 EUR (cijena iz config.py, provjerite je na uplatnom mjestu) · Joker: 10 × cijena nije upisana (ulog za Joker nije u provjeri budžeta) · budžet 87,50 EUR · već uplaćeno: ništa · pravila: bez susjednih isključeno, max zajedničkih između sustava ne ograničava (5).

| Kriterij (točno, svih 317.657.340 ishoda) | 50 sustava (izabrano) | 50 slučajnih sustava (prosjek 20) | granica 50 sustava | 350 slučajnih zasebnih kombinacija (prosjek 20) | granica 350 kombinacija |
|---|---:|---:|---:|---:|---:|
| P(bilo koji dobitak) | 97,5571 % | 86,7573 % | 100,0000 % | 99,9785 % | 100,0000 % |
| P(4+) | 15,4867 % | 14,4988 % | 15,5984 % | 38,6117 % | 48,7719 % |
| P(5+) | 0,49416 % | 0,49309 % | 0,49416 % | 1,0047 % | 1,0098 % |
| P(5+1 ili bolje) | 0,029418 % | 0,029415 % | 0,029418 % | 0,030076 % | 0,030080 % |
| P(6) | 1 : 23.272 | 1 : 23.272 | 1 : 23.272 | 1 : 23.272 | 1 : 23.272 |

Pretraga: 20 pokretanja (seedovi iz secrets); u svakom kaljenje 200.000.000 koraka na točnim parnim preklapanjima pokrivenosti, zatim lokalna pretraga s točnim brojačima svih 8.145.060 izvlačenja; leksikografski 5+ → 4+ → bilo koji. P(4+) u 20 pokretanja: 15,4744 % – 15,4867 %; jednako dobrih na vrhu: 1 (bira secrets).
Provjere: brojači pretrage = C evaluator za svih 20; jedan sustav i parna preklapanja (m = 0..7) = C evaluator; svih 350 kombinacija različito; lokalni optimum (nijedna zamjena jednog broja ne poboljšava).

Napomene:
- U punom sustavu od 7 brojeva svake dvije kombinacije dijele 5 brojeva, pa 50 sustava pokrivaju manje izvlačenja od 350 zasebnih kombinacija istog uloga (zadnja dva stupca). Očekivani povrat po euru isti je za svaki izbor; sustav samo grupira dobitke (npr. 6 pogodaka u sustavu od 7 = jedna šestica i šest petica).
- Između sustava najviše 2 zajednička broja, pa su P(5+) i P(5+1 ili bolje) na gornjoj granici; max_zajednickih u listu „kombinacije” je 5 jer to vrijedi unutar svakog sustava.
- Pravila koja ne podižu nijednu vjerojatnost nisu uključena; „najbolje prakse” ovdje su točan izračun i pretraga, ne izbor „sretnih” ili „nepopularnih” brojeva (svi 1–45 ravnopravni).
- Backtest (samo informativno, 2108 izvlačenja 1995-03-12 – 2026-12-17): bilo koji dobitak 2060 (očekivano 2.056,5), 4+ 365 (326,5), 5+ 9 (10,4). Prošla izvlačenja ne utječu na buduća.

## Joker (10 brojeva): P(barem jedan pogađa k znamenki zaredom)

| k | zdesna (zadnjih k) | slijeva (prvih k) | 10 slučajnih, zdesna (prosjek 20) | granica |
|---|---:|---:|---:|---:|
| 1 | 100,0000 % | 100,0000 % | 68,5000 % | 100,0000 % |
| 2 | 10,0000 % | 10,0000 % | 9,6500 % | 10,0000 % |
| 3 | 1,0000 % | 1,0000 % | 0,99500 % | 1,0000 % |
| 4 | 0,10000 % | 0,10000 % | 0,10000 % | 0,10000 % |
| 5 | 0,010000 % | 0,010000 % | 0,010000 % | 0,010000 % |
| 6 | 0,0010000 % | 0,0010000 % | 0,0010000 % | 0,0010000 % |

Pravila Jokera (s koje strane se pogađa, koji razredi donose dobitak i koliko, cijena, može li se broj birati) nisu provjerena: službene stranice nisu bile dostupne. Na svakom od 6 mjesta svaka je znamenka najviše jednom, pa je vjerojatnost za svaki k najveća moguća i zdesna i slijeva. Ako Joker broj dodjeljuje uplatni terminal, ovi brojevi se ne mogu upisati.

## Sustavi (isti popis: kombinacije.xlsx, list „sustavi”)

1) 01 02 12 16 24 31 39 · 2) 01 03 06 08 18 22 30 · 3) 01 04 05 15 25 27 29  
4) 01 09 26 33 40 43 44 · 5) 01 10 28 32 34 42 45 · 6) 01 11 13 14 19 38 41  
7) 01 20 21 23 35 36 37 · 8) 02 03 20 29 38 42 44 · 9) 02 04 07 08 34 35 41  
10) 02 05 07 10 18 19 43 · 11) 02 06 13 15 21 23 26 · 12) 02 09 11 22 25 28 36  
13) 02 14 17 27 30 32 33 · 14) 02 27 37 39 40 41 45 · 15) 03 04 12 15 28 33 41  
16) 03 05 11 26 31 35 45 · 17) 03 07 23 24 32 36 40 · 18) 03 09 17 19 25 33 37  
19) 03 10 13 25 34 39 44 · 20) 03 14 16 21 27 34 43 · 21) 04 06 11 16 20 32 40  
22) 04 09 10 14 23 29 31 · 23) 04 13 22 31 32 37 43 · 24) 04 17 18 21 24 44 45  
25) 04 19 26 30 36 39 42 · 26) 05 06 12 14 36 37 44 · 27) 05 08 09 21 32 38 39  
28) 05 11 18 23 33 34 39 · 29) 05 13 20 24 28 30 40 · 30) 05 16 17 22 23 41 42  
31) 06 07 21 25 31 33 42 · 32) 06 09 19 20 24 34 45 · 33) 06 17 28 29 35 39 43  
34) 07 09 12 13 27 35 42 · 35) 07 11 29 30 34 37 44 · 36) 07 14 15 20 22 39 45  
37) 07 16 18 26 28 37 38 · 38) 08 10 11 12 17 20 26 · 39) 08 11 15 24 37 42 43  
40) 08 13 16 29 33 36 45 · 41) 08 14 18 25 35 40 42 · 42) 08 19 23 27 28 31 44  
43) 09 10 15 16 21 30 41 · 44) 10 22 24 27 33 35 38 · 45) 12 19 21 22 29 34 40  
46) 12 23 25 30 38 43 45 · 47) 14 24 25 26 29 32 41 · 48) 15 16 18 19 32 35 44  
49) 15 17 31 34 36 38 40 · 50) 18 20 27 31 36 41 43  

Joker: 083520, 912104, 259077, 820846, 107932, 536795, 474261, 661618, 348389, 795453
