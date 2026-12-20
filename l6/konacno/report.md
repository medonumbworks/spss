# Loto 6 – konačni popis: 300 kombinacija za izvlačenje u nedjelju 20.12.2026

Generirano 20.12.2026. 04:02 · `kombinacije.xlsx` (list „kombinacije”, bez formula): br 1–200 = već odigrane (status „odigrana”, played.txt), br 201–300 = 100 kombinacija (status „za uplatu”, izbor100/kombinacije.xlsx).

Ulog za uplatu: 100 × 0,25 EUR = 25,00 EUR (cijena iz config.py, nije provjerena na uplatnom mjestu); odigrane: 200 × 0,25 EUR = 50,00 EUR.

| Kriterij | Svih 300 | Gornja granica (300) |
|---|---:|---:|
| P(bilo koji dobitak) | 99,9994 % | 100,0000 % |
| P(4+) | 37,9825 % | 41,8045 % |
| P(5+) | 0,86556 % | 0,86556 % |
| P(5+1 ili bolje) | 0,025782 % | 0,025782 % |
| P(6) | 1 : 27.150 | 1 : 27.150 |

Napomene:
- Brojke računa C evaluator točno (svih 317.657.340 ishoda) iz zapisane datoteke `kombinacije.xlsx`.
- Najviše zajedničkih brojeva između dviju kombinacija: 3 (stupac max_zajednickih); zato su P(5+) i P(5+1 ili bolje) na gornjoj granici.
- Sve kombinacije pojedinačno su jednako vjerojatne; P(6) = 300/8.145.060.
- Nakon izvlačenja: `python3 check.py B1 B2 B3 B4 B5 B6 DOPUNSKI --dir konacno` provjeri svih 300.
