# Loto 6 – 16 kombinacija za izvlačenje u nedjelju 20.12.2026

Generirano 20.12.2026. 11:06 · ulog 4,00 EUR = 16 × 0,25 EUR (cijena iz config.py, provjerite je na uplatnom mjestu) · budžet 4,00 EUR · BEZ_SUSJEDNIH = True · MAX_ZAJEDNICKIH = 5 · već uplaćeno (played.txt): 0

```text
  1) 01 03 07 22 32 45    2) 01 04 06 27 36 43
  3) 02 04 17 25 32 37    4) 02 05 22 27 29 44
  5) 02 06 20 26 39 45    6) 03 05 17 26 34 43
  7) 03 06 15 28 37 44    8) 04 07 15 29 34 39
  9) 05 07 20 25 28 36   10) 08 12 19 24 31 42
 11) 08 13 18 30 33 41   12) 09 11 16 23 30 42
 13) 09 14 18 24 35 38   14) 10 12 21 23 38 41
 15) 10 13 16 31 35 40   16) 11 14 19 21 33 40
```

| Kriterij | Skup | Prosjek 20 slučajnih | Gornja granica | Trošak BEZ_SUSJEDNIH | Trošak MAX_ZAJEDNICKIH |
|---|---:|---:|---:|---:|---:|
| P(bilo koji dobitak) | 35,3231 % | 32,0533 % | 38,1345 % | 0 (preimenovanje) | ne ograničava (5) |
| P(4+) | 2,2296 % | 2,2084 % | 2,2296 % | 0 (preimenovanje) | ne ograničava (5) |
| P(5+) | 0,046163 % | 0,046158 % | 0,046163 % | 0 (preimenovanje) | ne ograničava (5) |
| P(5+1 ili bolje) | 0,0013751 % | 0,0013751 % | 0,0013751 % | 0 (preimenovanje) | ne ograničava (5) |
| P(6) | 1 : 509.066 | 1 : 509.066 | 1 : 509.066 | – | – |
| P(povrat), P(≥ PRAG_VELIKI) | nije izračunato: prizes.csv nema iznose | – | – | – | – |

Ulog **4,00 EUR** · očekivani povrat i gubitak: nije izračunato (prizes.csv nema iznose).

Napomene:
- Sve kombinacije jednako su vjerojatne; P(6) = N/8.145.060 i očekivani povrat po euru ne ovise o metodi (provjereno točnim prebrojavanjem).
- P(5+) i P(5+1 ili bolje) su na gornjoj granici jer nijedan par ne dijeli više od 3 broja (činjenica 4); bez pravila MAX_ZAJEDNICKIH to je postigla optimizacija (prvi kriterij), a više ne može ni jedna metoda.
- P(4+) je na gornjoj granici jer nijedan par ne dijeli više od 1 broja (dvije kombinacije mogu obje imati 4+ samo uz 2 zajednička broja); ostaje P(bilo koji).
- Optimizirano leksikografski: P(5+), zatim P(4+), zatim P(bilo koji); 20 pokretanja SA i 2 skupa iz kandidati.txt, svaki dorađen kaljenjem s točnim brojačima svih 8.145.060 izvlačenja (P(5+) i P(4+) se pri tome ne smiju smanjiti); među jednako dobrima (razlika < 0,0001 pp) bira secrets; izabran je skup 2 iz kandidati.txt (najbolje pokretanje SA nakon dorade: P(bilo koji) 35,3102 %). Sve brojke su točne (svih 317.657.340 ishoda).
- BEZ_SUSJEDNIH bez troška: najbolji skup traži se bez tog pravila, a zatim se brojevi preimenuju (permutacija 1–45, secrets) tako da nijedna kombinacija nema dva uzastopna broja. Izvlačenje je simetrično na preimenovanje brojeva, pa su sve vjerojatnosti iste (provjereno točnim prebrojavanjem).
- Backtest (history.csv, izvlačenja: 2108; samo informativno): skup bi imao dobitak u 739, 4+ u 44, 5+ u 2 izvlačenja; prosjek 20 slučajnih: 685,4 / 47,4 / 1,4. Prošla izvlačenja ne predviđaju buduća i nisu utjecala na izbor.
