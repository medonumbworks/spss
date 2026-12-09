# Loto 7 (7/35): 10 kombinacija s najvećim pokrivanjem

`loto7_kombinacije.py` slaže 10 jednostavnih kombinacija tako da se svaki broj
od 1 do 35 pojavljuje točno dvaput, a bilo koje dvije kombinacije dijele
najviše jedan broj. Kombinacije su vrhovi grafa K10 bez Hamiltonovog ciklusa,
a brojevi su njegovi bridovi. Brojevi se zatim raspoređuju tako da se izbjegnu
popularni uzorci: rođendani, nizovi, linije na listiću i nedavna izvlačenja.

Skripta točno računa vjerojatnosti prolazom kroz svih 6.724.520 izvlačenja i
svih 28 mogućih dopunskih brojeva. Rezultat uspoređuje s 10 nasumičnih
(quick-pick) kombinacija i χ² testom provjerava imaju li "vrući" brojevi ikakvu
značajnost.

```
python3 tools/loto7/loto7_kombinacije.py            # treba numpy >= 2.0
python3 tools/loto7/loto7_kombinacije.py --seed 20261212   # novi skup za drugo kolo
```

Prije novog kola dodaj zadnja izvlačenja na početak `podaci.json`
(`zadnja_izvlacenja`).

## Kolo 98 (srijeda, 9. 12. 2026.), seed 20261209

| # | kombinacija |
|---|---|
| 1 | 1 3 12 18 20 29 35 |
| 2 | 1 4 15 21 24 28 30 |
| 3 | 2 4 11 22 23 31 33 |
| 4 | 2 8 14 15 19 27 35 |
| 5 | 3 7 9 22 25 30 34 |
| 6 | 5 8 10 18 21 31 32 |
| 7 | 5 14 16 17 23 26 34 |
| 8 | 6 9 12 16 24 27 33 |
| 9 | 6 10 13 17 25 28 29 |
| 10 | 7 11 13 19 20 26 32 |

| P(barem jedna od 10 dobitna) | ovaj skup | 10 nasumičnih |
|---|---|---|
| bilo koji dobitak (i 0+1) | 58,87 % | 55,35 % |
| 3+1 ili bolje | 32,00 % | 28,86 % |
| 4 ili bolje | 18,05 % | 16,83 % |
| 7 (jackpot) | 1 : 672.452 | 1 : 672.452 |

Na 500 izvlačenja (2022.–2026.) χ² test daje χ² = 37,6, df = 34, p = 0,31:
nema dokaza da ijedan broj izlazi češće od ostalih.

Nijedna metoda ne povećava šansu da pogodi pojedina kombinacija. Očekivani
povrat je oko 0,45 € po uloženom euru.
