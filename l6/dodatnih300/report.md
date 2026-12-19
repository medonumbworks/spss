# Loto 6 – 300 kombinacija za izvlačenje u nedjelju 20.12.2026

Generirano 19.12.2026. 20:49 · ulog 75,00 EUR = 300 × 0,25 EUR (cijena iz config.py, provjerite je na uplatnom mjestu) · budžet 75,00 EUR · BEZ_SUSJEDNIH = False · MAX_ZAJEDNICKIH = 5 · već uplaćeno (played.txt): 200

Svih 300 kombinacija je u `kombinacije.xlsx` (list „kombinacije”); izvještaj ih ne ponavlja da ostane na jednoj stranici.

| Kriterij | Skup | Prosjek 20 slučajnih | Gornja granica | Trošak BEZ_SUSJEDNIH | Trošak MAX_ZAJEDNICKIH |
|---|---:|---:|---:|---:|---:|
| P(bilo koji dobitak) | 99,9985 % | 99,9265 % | 100,0000 % | isključeno | ne ograničava (5) |
| P(4+) | 37,6039 % | 34,1923 % | 41,8045 % | isključeno | ne ograničava (5) |
| P(5+) | 0,86556 % | 0,86186 % | 0,86556 % | isključeno | ne ograničava (5) |
| P(5+1 ili bolje) | 0,025782 % | 0,025780 % | 0,025782 % | isključeno | ne ograničava (5) |
| P(6) | 1 : 27.150 | 1 : 27.150 | 1 : 27.150 | – | – |
| P(povrat), P(≥ PRAG_VELIKI) | nije izračunato: prizes.csv nema iznose | – | – | – | – |

Portfelj = uplaćene (played.txt: 200) + nove (300) = 500 kombinacija:

| Kriterij | Samo uplaćene (200) | Uplaćene + nove (500) | Uplaćene + 300 slučajnih (prosjek 20) | Gornja granica (500) |
|---|---:|---:|---:|---:|
| P(bilo koji dobitak) | 99,9368 % | 100,0000 % | 99,9999 % | 100,0000 % |
| P(4+) | 26,3787 % | 57,4793 % | 51,5310 % | 69,6741 % |
| P(5+) | 0,57704 % | 1,4426 % | 1,4338 % | 1,4426 % |
| P(5+1 ili bolje) | 0,017188 % | 0,042971 % | 0,042964 % | 0,042971 % |
| P(6) | 1 : 40.725 | 1 : 16.290 | 1 : 16.290 | 1 : 16.290 |

Ulog **75,00 EUR** · očekivani povrat i gubitak: nije izračunato (prizes.csv nema iznose).

Napomene:
- Sve kombinacije jednako su vjerojatne; P(6) = N/8.145.060 i očekivani povrat po euru ne ovise o metodi (provjereno točnim prebrojavanjem).
- P(5+) i P(5+1 ili bolje) su na gornjoj granici jer nijedan par (ni u portfelju) ne dijeli više od 3 broja (činjenica 4); bez pravila MAX_ZAJEDNICKIH to je postigla optimizacija (prvi kriterij), a više ne može ni jedna metoda.
- Optimizirano leksikografski: P(5+), zatim P(4+), zatim P(bilo koji); 20 pokretanja SA, među jednako dobrima (razlika < 0,0001 pp) bira secrets. Sve brojke su točne (svih 317.657.340 ishoda).
- Uplaćene kombinacije (played.txt: 200) ulaze u pretragu kao fiksne, pa se optimizira portfelj; prva tablica prikazuje samo nove, druga cijeli portfelj.
- Backtest (history.csv, izvlačenja: 2108; samo informativno): novi skup bi imao dobitak u 2108, 4+ u 786, 5+ u 17 izvlačenja; prosjek 20 slučajnih: 2.106,4 / 715,0 / 18,1. Portfelj: 2108 / 1202 / 26 (samo uplaćene: 2106 / 531 / 9; uplaćene + slučajni: 2.108,0 / 1.066,3 / 27,0). Prošla izvlačenja ne predviđaju buduća i nisu utjecala na izbor.
