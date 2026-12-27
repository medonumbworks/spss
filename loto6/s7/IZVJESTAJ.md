# Loto 6: 24 jednostavne kombinacije + puni sistem 7

Kolo 104, nedjelja 27. prosinca 2026. Cijena 31 x 0,25 = 7,75 EUR. Cilj: najveća šansa za prva tri razreda (6, 5+1, 5), zatim što veći iznos pri pogotku.

```
 1.  1  2 31 38 39 40
 2.  1  2 36 37 38 45
 3.  1 20 39 41 42 43
 4.  1 27 28 34 35 36
 5.  1 28 29 30 44 45
 6.  6 28 29 36 37 38
 7.  9 10 35 36 38 39
 8. 10 11 36 37 39 40
 9. 13 14 16 38 39 40
10. 13 14 35 36 37 39
11. 14 15 16 40 42 43
12. 14 15 28 43 44 45
13. 15 16 18 39 40 41
14. 15 16 37 38 44 45
15. 16 17 18 38 39 45
16. 17 18 40 41 43 44
17. 18 19 20 41 42 45
18. 18 20 21 37 43 44
19. 19 20 36 43 44 45
20. 20 21 34 36 37 38
21. 24 25 26 37 39 40
22. 25 26 38 39 41 42
23. 26 27 28 40 41 43
24. 28 30 31 37 38 39

S7: 14 15 36 37 38 40 41
```

| U jednom kolu | Slučajnih 24 + sistem 7 | Plan |
|---|---|---|
| Šestica | 1 : 262.744 | 1 : 262.744 (dokazani maksimum) |
| 5+1 ili bolje | 1 : 37.722 | 1 : 37.722 (dokazani maksimum) |
| 5 ili bolje | 1 : 1.264 | 1 : 1.264 (dokazani maksimum, 6.445 od 8.145.060 kola) |
| Prosječni neto dobitak kad pogodi 5 ili bolje, bez jackpota (procjena) | 1.203 EUR | 1.523 EUR |
| Očekivani neto iz prva tri razreda (procjena) | 1,37 EUR | 1,63 EUR (+18 %) |
| Očekivani neto ukupno (procjena) | 3,19 EUR | 3,80 EUR od 7,75 EUR |
| 4 ili bolje | 3,59 % | 3,43 % |
| Bilo koji dobitak | 46,2 % | 37,4 % |

- Sigurna petica: jedna kombinacija pokriva 235 od 8.145.060 kola, pa treba najmanje 34.660 kombinacija (8.665 EUR).
- Maksimum za 5+: dvije stavke pobjeđuju u istom kolu s 5+ samo ako dijele 4 ili više brojeva; u planu dijele najviše 3.
- Sistem 14 15 36 37 38 40 41 najbolji je po modelu od svih 45.379.620 sistema.
- Vrijednost prva tri razreda (tablica modela): plan 1,7144, najbolji nađeni 1,7314, dokazana gornja granica 1,7340. Dopušteno je 1 % ispod najboljeg radi više manjih dobitaka.
- Izbačene su i kombinacije od dva niza po tri uzastopna broja (780).
- Test metode: 4 od 4 mala primjera s dokazanim optimumom, još 2 bez potpunog dokaza jednaka.
- Stvarne isplate u 309 kola: trojke 210 puta, isplata 14 % iznad prosjeka; četvorke 11 puta, 18 % iznad prosjeka; petica nijedna (očekivano 0,28).
- Umjesto sistema 7 još 7 običnih kombinacija za isti novac: 5 ili bolje 1 : 1.118 umjesto 1 : 1.264, ista šansa za šesticu.
- Nepotvrđeno: jackpot 150.000 EUR večeras, cijena sistema 7 (1,75 EUR). Fizička pristranost, vrući/hladni brojevi i strojno učenje nisu dali ništa (../IZVJESTAJ.md, dio 4).
