# Loto 7 – 22 kombinacije za izvlačenje u subotu 19.12.2026

Generirano 19.12.2026. 09:25 · ulog 22,00 EUR (budžet 22,00 EUR) · BEZ_SUSJEDNIH = False · MAX_ZAJEDNICKIH = 6 · već uplaćeno (played.txt): 0

```text
  1) 01 02 04 06 20 28 30     2) 01 02 10 25 27 31 34
  3) 01 03 09 13 18 21 29     4) 01 04 07 11 23 34 35
  5) 01 06 12 15 23 25 26     6) 02 03 07 08 16 19 26
  7) 02 14 15 18 24 33 35     8) 03 04 11 14 22 25 32
  9) 03 05 06 17 20 27 35    10) 04 05 13 15 16 22 34
 11) 04 10 12 17 19 21 33    12) 05 07 09 17 18 25 30
 13) 05 08 23 25 28 29 33    14) 05 10 11 21 24 26 28
 15) 06 08 09 12 24 32 34    16) 07 12 13 14 22 27 28
 17) 08 09 10 11 15 27 30    18) 09 19 20 22 23 24 31
 19) 11 12 16 18 20 29 31    20) 13 26 30 31 32 33 35
 21) 14 16 21 23 27 30 32    22) 15 17 19 28 29 32 34
```

| Kriterij | Skup | Prosjek 20 slučajnih | Gornja granica | Trošak BEZ_SUSJEDNIH | Trošak MAX_ZAJEDNICKIH |
|---|---:|---:|---:|---:|---:|
| P(bilo koji dobitak) | 87,8954 % | 82,8788 % | 100,0000 % | iskljuceno | ne ogranicava (6) |
| P(4+) | 37,6213 % | 33,2363 % | 40,1737 % | iskljuceno | ne ogranicava (6) |
| P(5+) | 2,6615 % | 2,6279 % | 2,6615 % | iskljuceno | ne ogranicava (6) |
| P(6+) | 0,064451 % | 0,064448 % | 0,064451 % | iskljuceno | ne ogranicava (6) |
| P(6+1 ili bolje) | 0,0026173 % | 0,0026173 % | 0,0026173 % | iskljuceno | ne ogranicava (6) |
| P(7) | 1 : 305.660 | 1 : 305.660 | 1 : 305.660 | – | – |
| P(povrat), P(≥ PRAG_VELIKI) | nije izračunato: prizes.csv nema iznose | – | – | – | – |

Ulog **22,00 EUR** · očekivani povrat i gubitak: nije izračunato (prizes.csv nema iznose).

Napomene:
- P(povrat) i P(≥ PRAG_VELIKI) su procjene: iznosi su parimutuelni (ovise o broju dobitnika), a ovdje su prosjeci iz prizes.csv (za razred 7 trenutni jackpot).
- Sve kombinacije jednako su vjerojatne; P(7) = N/6.724.520 i očekivani povrat po euru ne ovise o metodi (provjereno točnim prebrojavanjem).
- P(6+) i P(6+1 ili bolje) su na gornjoj granici jer nijedan par ne dijeli više od 4 broja (činjenica 4); to nije rezultat optimizacije i ne može se povećati ni jednom metodom.
- Optimizirano leksikografski: P(5+), zatim P(4+), zatim P(bilo koji); 20 pokretanja SA, među jednako dobrima (razlika < 0,0001 pp) bira secrets. Sve brojke su točne (svih 188.286.560 ishoda).
- Trošak pravila = P(isti postupak bez pravila) − P(s pravilom); vrijednosti oko 0 su unutar šuma pretrage.
- Backtest (history.csv, izvlačenja: 852; samo informativno): skup bi imao dobitak u 742, 4+ u 319, 5+ u 22 izvlačenja; prosjek 20 slučajnih skupova: 706,5 / 279,3 / 21,0. Prošla izvlačenja ne predviđaju buduća i nisu utjecala na izbor.
