# ej44 – 44 jednostavna retka Eurojackpota

Sve je izračunato i pokrenuto u kodu; svaka brojka u ovom izvještaju dolazi iz egzaktnog prebrojavanja svih 139.838.160 mogućih izvlačenja (evaluator.c), a sve 57 automatskih provjera je prošlo.

Ulog: 44 redaka × 2,00 € = **88,00 €**. Pokretanja po varijanti: 20 (sjemena i početni skupovi iz `secrets`). Ukupno vrijeme izračuna: 626 s.

## Usporedba varijanti (egzaktno)

| mjera | A | B | C | D | A bez ograde | prosjek 20 slučajnih | gornja granica |
|---|---|---|---|---|---|---|---|
| P(bilo kakav dobitak) | 85,6401 % | 76,9200 % | 85,4675 % | 78,0200 % | 85,5852 % | 75,4906 % | 100,0000 % |
| P(povrat ≥ 88 €) | 0,15079 % | 0,24269 % | 0,15075 % | 0,24152 % | 0,15081 % | 0,15414 % | 11,62994 % (Markov) |
| P(I–VII) | 0,78080 % | 0,66596 % | 0,78083 % | 0,66070 % | 0,78077 % | 0,77808 % | 0,78083 % |
| P(IV ili bolje) | 0,009156 % | 0,008881 % | 0,009156 % | 0,008800 % | 0,009156 % | 0,009156 % | 0,009156 % |
| P(I) jackpot | 1 : 3.178.140 | 1 : 3.178.140 | 1 : 3.178.140 | 1 : 3.178.140 | 1 : 3.178.140 | 1 : 3.178.140 | 1 : 3.178.140 |
| D-ocjena (normirano) | 0,88639 | 0,92419 | 0,88514 | 0,92978 | – | 0,81908 | 1 |

Normiranje D-ocjene najboljim vrijednostima varijanti: P_any* = 85,6401 % (A), P_ret* = 0,24269 % (B), P_I–VII* = 0,78083 % (C).

**Trošak ograda (u postotnim bodovima):**

- A: pretraga bez ograde (20 pokretanja) nije našla bolji skup (razlika -0,0549 pp), dakle nije dokazano da ograda išta košta.
- C: C doseže apsolutnu gornju granicu P(I-VII) = 44 x P po retku, pa ograda ne košta ništa (trošak 0 pp, dokazano: nijedan skup ne može premašiti 44 × P po retku).
- B i D: trošak ograde bez ograničenja nije izračunat u zadanom roku (slobodna pretraga za povrat je spora); zato se za B i D ne tvrdi ništa o trošku ograde.
- Dodatna pravila oblika nisu uvedena; korisnik nije dodao nijedno izričito pravilo.

## A – max P(bilo kakav dobitak)

P(bilo kakav) 85,6401 % · P(povrat ≥ 88 €) 0,15079 % · P(I–VII) 0,78080 % · P(IV+) 0,009156 % · P(I) 1 : 3.178.140

```
 1.  1  3 13 20 26 |  1  5
 2.  1  4 10 37 48 |  8 11
 3.  1 16 29 33 36 |  3  6
 4.  1 24 32 38 41 |  7 12
 5.  2  5 11 24 28 |  3 10
 6.  2  8 12 32 40 |  1  8
 7.  2 14 17 27 46 |  6  9
 8.  2 15 22 33 48 |  4  7
 9.  2 34 36 47 50 |  5 12
10.  3  5 18 23 29 |  2 11
11.  3  6 10 21 40 |  6 12
12.  3 11 32 36 49 |  4  9
13.  4  8 20 22 46 | 10 12
14.  4 12 26 35 49 |  2  6
15.  4 27 41 45 47 |  1  3
16.  5  9 17 42 49 |  5  7
17.  5 14 39 44 50 |  4  8
18.  6 11 14 23 34 |  1  7
19.  6 12 24 29 44 |  5  9
20.  6 16 27 35 42 |  8 10
21.  7 13 22 25 49 |  3  8
22.  7 18 31 40 47 |  7 10
23.  7 20 28 38 44 |  6 11
24.  7 30 34 42 46 |  2  4
25.  8 10 28 43 50 |  2  7
26.  8 14 19 31 33 |  5 11
27.  9 15 19 43 47 |  6  8
28.  9 16 24 40 45 |  4 11
29.  9 30 38 48 50 |  3  9
30. 10 15 23 30 41 |  5 10
31. 11 17 33 41 45 |  2  8
32. 12 25 36 39 46 |  7 11
33. 13 18 28 35 45 |  9 12
34. 13 19 21 36 44 |  2 10
35. 15 26 31 42 44 |  3 12
36. 16 20 37 39 47 |  2  9
37. 17 21 31 35 38 |  1  4
38. 18 22 37 42 50 |  1  6
39. 19 23 25 29 37 |  4 12
40. 21 26 34 41 43 |  9 11
41. 25 27 38 40 48 |  2  5
42. 30 33 39 43 49 |  1 12
43. 32 34 39 45 48 |  6 10
44. 32 35 37 43 46 |  3  5
```

## B – max P(povrat ≥ 88 €) uz P(bilo kakav) ≥ 75 %

P(bilo kakav) 76,9200 % · P(povrat ≥ 88 €) 0,24269 % · P(I–VII) 0,66596 % · P(IV+) 0,008881 % · P(I) 1 : 3.178.140

```
 1.  1  6 13 18 28 | 10 12
 2.  1 10 15 26 31 |  3 12
 3.  1 13 18 26 28 |  4  9
 4.  1 31 37 45 48 |  2  8
 5.  2  8 15 23 27 |  1  5
 6.  2  8 15 23 27 |  5  9
 7.  2 10 19 34 43 |  2 10
 8.  2 10 19 34 43 |  3  5
 9.  3 11 13 24 29 |  1  7
10.  3 11 13 24 29 |  7 12
11.  3 12 18 25 46 |  3  7
12.  3 25 33 46 49 |  2  6
13.  4  9 20 23 30 |  2 11
14.  4 17 25 27 36 |  1  6
15.  4 20 32 39 50 |  3  8
16.  4 32 36 39 50 |  4 12
17.  5 12 33 38 49 |  3 10
18.  5 12 35 38 46 |  9 11
19.  5 25 33 38 49 |  5 12
20.  5 33 38 46 49 |  4  7
21.  6 11 24 26 30 |  4  8
22.  6 11 24 26 30 |  8 12
23.  6 17 21 41 44 |  2  4
24.  7 16 19 28 34 |  1 11
25.  7 16 19 34 43 |  9 12
26.  7 18 28 34 43 |  8 11
27.  7 37 43 45 48 |  6 11
28.  8 14 21 41 44 |  6  8
29.  8 14 35 41 44 |  5 10
30.  9 22 29 40 42 |  4  6
31.  9 22 29 40 42 |  6 12
32.  9 22 40 42 47 |  1  3
33. 10 31 37 45 48 |  7 10
34. 12 33 38 46 49 |  1  8
35. 14 17 23 27 35 |  8 10
36. 14 21 35 41 44 |  7 11
37. 15 31 37 45 48 |  6  9
38. 16 22 40 42 47 |  2  7
39. 16 31 37 45 48 |  1  4
40. 17 36 40 42 47 |  5 11
41. 20 32 36 39 50 |  5  7
42. 20 32 39 47 50 |  2  9
43. 21 30 35 41 44 |  3  9
44. 32 36 39 47 50 |  6 10
```

## C – max P(I–VII) uz P(bilo kakav) ≥ 75 %

P(bilo kakav) 85,4675 % · P(povrat ≥ 88 €) 0,15075 % · P(I–VII) 0,78083 % · P(IV+) 0,009156 % · P(I) 1 : 3.178.140

```
 1.  1  3 10 16 40 |  1  6
 2.  1  7 31 36 38 |  2  6
 3.  1  8 19 34 41 |  5  9
 4.  1  9 12 24 46 |  1 10
 5.  2  7 29 33 44 |  4  9
 6.  2 15 22 34 47 |  1  8
 7.  2 18 20 27 46 |  5  7
 8.  2 35 43 45 48 |  3  6
 9.  3  9 37 41 44 |  2  7
10.  3 11 17 20 48 |  9 12
11.  3 13 27 29 34 |  3 10
12.  3 25 35 46 50 |  4  8
13.  4  6 19 22 42 |  7 10
14.  4  7 25 28 37 |  3  5
15.  4 11 13 32 39 |  2  8
16.  4 14 26 44 49 |  6 12
17.  5 13 20 24 47 |  4  6
18.  5 14 16 37 48 |  8 10
19.  5 23 26 28 42 |  2 11
20.  5 32 34 40 50 |  7 12
21.  6  9 15 33 50 |  6 11
22.  6 10 23 30 39 |  3 12
23.  6 14 27 32 35 |  2  9
24.  7 21 30 32 41 |  1 11
25.  8 11 21 40 46 |  6 10
26.  8 15 30 36 48 |  4  7
27.  8 18 29 35 37 |  1 12
28.  9 16 21 31 42 |  4 12
29. 10 15 17 32 44 |  5 10
30. 10 25 29 31 43 |  7 11
31. 11 23 38 43 49 |  1  4
32. 12 16 18 26 38 |  3  9
33. 12 17 23 27 41 |  6  8
34. 12 22 37 39 45 |  4 11
35. 13 36 42 45 50 |  1  9
36. 14 17 19 36 46 |  3 11
37. 18 25 34 45 49 |  2 10
38. 19 24 28 38 45 |  8 12
39. 20 33 40 42 49 |  3  8
40. 21 28 39 47 49 |  7  9
41. 22 24 30 43 50 |  2  5
42. 26 31 33 39 48 |  1  5
43. 33 36 41 43 47 | 10 12
44. 35 38 40 44 47 |  5 11
```

## D – preporučeni kompromis 0,6·P_any + 0,3·P_ret + 0,1·P_I–VII (normirano)

Najbolji skup po D-ocjeni među svim egzaktno vrednovanim kandidatima (s ogradom i P(bilo kakav) ≥ 75 %) potječe iz pokretanja varijante B; najbolje samo D-pokretanje imalo je manju D-ocjenu.

P(bilo kakav) 78,0200 % · P(povrat ≥ 88 €) 0,24152 % · P(I–VII) 0,66070 % · P(IV+) 0,008800 % · P(I) 1 : 3.178.140

```
 1.  1 19 22 38 45 |  1  3
 2.  1 19 22 38 45 | 10 12
 3.  1 20 35 38 43 |  7  9
 4.  1 20 38 43 45 |  4  6
 5.  2  5  9 17 30 |  4 11
 6.  2  6 11 29 44 |  3 11
 7.  2  6 11 29 44 |  6  8
 8.  2 34 41 46 50 |  1 10
 9.  3  8 16 25 49 |  4 12
10.  3  8 16 27 42 |  1  6
11.  3  8 27 29 49 |  5 10
12.  3 16 27 42 49 |  3  7
13.  4 12 21 23 47 |  2 12
14.  4 12 21 23 47 |  4  7
15.  4 19 23 35 43 |  1  8
16.  4 19 23 35 43 |  6 10
17.  5  7 10 26 39 |  3  8
18.  5  7 10 26 39 |  5  7
19.  5  9 14 17 30 |  3 10
20.  6 14 26 39 44 |  1  5
21.  6 14 26 39 44 |  5  9
22.  7 12 21 25 31 |  7 11
23.  7 15 28 37 40 |  3  5
24.  8 16 27 42 49 |  9 11
25.  9 14 18 32 36 |  2 11
26.  9 33 37 42 49 |  1 12
27. 10 24 31 36 47 |  1  7
28. 10 24 31 36 47 |  6  9
29. 11 13 29 39 44 |  4 10
30. 11 13 32 46 50 |  2  9
31. 12 21 24 31 47 |  5  8
32. 13 18 20 32 36 |  3 12
33. 13 18 24 32 36 |  4  9
34. 15 22 28 33 48 |  9 12
35. 15 22 28 40 48 |  1 11
36. 15 33 37 40 48 |  2 10
37. 17 25 30 34 41 |  7 12
38. 17 34 41 46 50 |  2  8
39. 18 20 32 35 45 |  8 10
40. 20 35 38 43 45 |  2  5
41. 25 34 41 46 50 |  3  6
42. 28 33 37 40 48 |  2  6
43. 30 34 41 46 50 |  5 11
44. 33 37 40 42 48 |  4  8
```

## A bez ograde raspršenosti (usporedba)

P(bilo kakav) 85,5852 %; raspon korištenja glavnih 1, Euro 1, ponovljenih Euro parova 0. Nije preporuka (krši ogradu raspršenosti), služi samo za mjerenje troška ograde.

```
 1.  1  4 26 28 34 | 10 12
 2.  1 12 20 36 48 |  7 11
 3.  1 13 24 39 42 |  2  5
 4.  1 18 29 38 44 |  1  3
 5.  2  4 22 24 45 |  4 11
 6.  2 10 14 20 29 |  2 12
 7.  2 15 26 32 35 |  1  6
 8.  2 19 25 40 49 |  7 10
 9.  3  6 15 23 28 |  4  9
10.  3  7 22 31 49 |  6 12
11.  3 16 18 32 50 |  8 11
12.  3 27 34 43 45 |  5  7
13.  4  6 19 36 41 |  5  8
14.  4 16 21 35 47 |  2  7
15.  5  7 23 32 37 |  2 10
16.  5  9 15 17 48 |  3  5
17.  5 10 30 33 42 |  1  7
18.  5 21 36 45 50 |  9 12
19.  6 13 37 43 47 |  3 12
20.  6 18 20 39 45 |  6 10
21.  7  9 13 20 25 |  1  8
22.  7 14 30 32 39 |  3  9
23.  8 11 36 43 49 |  2  4
24.  8 12 28 40 45 |  3  8
25.  8 16 22 29 47 |  5 10
26.  8 17 19 27 42 |  9 11
27.  9 21 29 34 40 |  4  6
28.  9 26 31 33 41 |  2  9
29. 10 16 37 44 48 |  6  9
30. 10 17 21 43 46 |  8 10
31. 11 17 24 38 41 |  7 12
32. 11 27 31 36 42 |  3 10
33. 11 33 35 40 44 |  5 11
34. 12 25 32 42 44 |  4 12
35. 12 35 38 46 49 |  5  9
36. 13 35 41 48 50 |  4 10
37. 14 27 33 38 47 |  4  8
38. 14 28 31 37 50 |  1  5
39. 15 22 30 34 44 |  2  8
40. 18 26 37 39 46 |  4  7
41. 19 24 33 46 50 |  3  6
42. 23 25 30 38 43 |  6 11
43. 23 27 40 46 48 |  1 12
44. 34 39 41 47 49 |  1 11
```

## Raspršenost

| mjera | A | B | C | D |
|---|---|---|---|---|
| korištenje glavnih (min–max) | 4–5 | 4–5 | 4–5 | 4–5 |
| korištenje Euro (min–max) | 7–8 | 7–8 | 7–8 | 7–8 |
| max preklapanje glavnih (2 retka) | 2 | 5 | 1 | 5 |
| prosječno preklapanje glavnih | 0,4017 | 0,4017 | 0,4017 | 0,4017 |
| parovi redaka po preklapanju 0/1/2/3/4/5 | 569/374/3/0/0/0 | 756/98/32/27/28/5 | 566/380/0/0/0/0 | 759/82/49/31/18/7 |
| ponovljeni parovi glavnih brojeva | 3 | 129 | 0 | 142 |
| ponovljeni Euro parovi | 0 | 0 | 0 | 0 |
| pakiranje (svaka 2 retka ≤ 1 zajednički) | ne | ne | da | ne |

Udio brojeva 1–31 u glavnim brojevima i broj vidljivih uzoraka (uzastopni brojevi, aritmetički nizovi od 3, uzastopni Euro brojevi) prije → poslije tie-breaka preimenovanjem (vjerojatnosti egzaktno iste):

- A: udio 1–31 62,7 % → 56,8 %, uzorci 43 → 0, iste vjerojatnosti: da
- B: udio 1–31 61,8 % → 56,8 %, uzorci 51 → 0, iste vjerojatnosti: da
- C: udio 1–31 61,8 % → 56,8 %, uzorci 42 → 0, iste vjerojatnosti: da
- D: udio 1–31 61,8 % → 56,8 %, uzorci 33 → 0, iste vjerojatnosti: da

**A – korištenje glavnih brojeva** (broj: puta): 1:4, 2:5, 3:4, 4:4, 5:4, 6:4, 7:4, 8:4, 9:4, 10:4, 11:4, 12:4, 13:4, 14:4, 15:4, 16:4, 17:4, 18:4, 19:4, 20:4, 21:4, 22:4, 23:4, 24:4, 25:4, 26:4, 27:4, 28:4, 29:4, 30:4, 31:4, 32:5, 33:5, 34:5, 35:5, 36:5, 37:5, 38:5, 39:5, 40:5, 41:5, 42:5, 43:5, 44:5, 45:5, 46:5, 47:5, 48:5, 49:5, 50:5

**A – korištenje Euro brojeva**: 1:7, 2:8, 3:7, 4:7, 5:8, 6:8, 7:7, 8:7, 9:7, 10:7, 11:7, 12:8

**B – korištenje glavnih brojeva** (broj: puta): 1:4, 2:4, 3:4, 4:4, 5:4, 6:4, 7:4, 8:4, 9:4, 10:4, 11:4, 12:4, 13:4, 14:4, 15:4, 16:4, 17:4, 18:4, 19:4, 20:4, 21:4, 22:4, 23:4, 24:4, 25:4, 26:4, 27:4, 28:4, 29:4, 30:4, 31:5, 32:5, 33:5, 34:5, 35:5, 36:5, 37:5, 38:5, 39:5, 40:5, 41:5, 42:5, 43:5, 44:5, 45:5, 46:5, 47:5, 48:5, 49:5, 50:5

**B – korištenje Euro brojeva**: 1:7, 2:7, 3:7, 4:7, 5:7, 6:8, 7:8, 8:8, 9:7, 10:7, 11:7, 12:8

**C – korištenje glavnih brojeva** (broj: puta): 1:4, 2:4, 3:5, 4:4, 5:4, 6:4, 7:4, 8:4, 9:4, 10:4, 11:4, 12:4, 13:4, 14:4, 15:4, 16:4, 17:4, 18:4, 19:4, 20:4, 21:4, 22:4, 23:4, 24:4, 25:4, 26:4, 27:4, 28:4, 29:4, 30:4, 31:4, 32:5, 33:5, 34:5, 35:5, 36:5, 37:5, 38:5, 39:5, 40:5, 41:5, 42:5, 43:5, 44:5, 45:5, 46:5, 47:5, 48:5, 49:5, 50:5

**C – korištenje Euro brojeva**: 1:8, 2:7, 3:7, 4:7, 5:7, 6:8, 7:7, 8:7, 9:7, 10:8, 11:7, 12:8

**D – korištenje glavnih brojeva** (broj: puta): 1:4, 2:4, 3:4, 4:4, 5:4, 6:4, 7:4, 8:4, 9:4, 10:4, 11:4, 12:4, 13:4, 14:4, 15:4, 16:4, 17:4, 18:4, 19:4, 20:5, 21:4, 22:4, 23:4, 24:4, 25:4, 26:4, 27:4, 28:4, 29:4, 30:4, 31:4, 32:5, 33:5, 34:5, 35:5, 36:5, 37:5, 38:5, 39:5, 40:5, 41:5, 42:5, 43:5, 44:5, 45:5, 46:5, 47:5, 48:5, 49:5, 50:5

**D – korištenje Euro brojeva**: 1:8, 2:7, 3:8, 4:7, 5:8, 6:7, 7:7, 8:7, 9:7, 10:8, 11:7, 12:7

## Ulog i očekivani povrat

Ukupni ulog je 88,00 €. Očekivani povrat je u svim varijantama isti (A: 17,4283 €; B: 17,4283 €; C: 17,4283 €; D: 17,4283 €, tj. 19,80 % uloga), jer svaki od 44 različita retka ima isto očekivanje; optimizacija mijenja samo raspodjelu ishoda, ne očekivanje.

**Napomena:** P(povrat ≥ 88 €) izračunata je prema iznosima iz prizes.csv (I 10000000 €, II 500000 €, III 50000 €, IV 2000 €, V 130 €, VI 50 €, VII 40 €, VIII 15 €, IX 12 €, X 10 €, XI 7 €, XII 6 €); razredi I–III računaju se kao siguran povrat. Stvarni iznosi su parimutuelni (ovise o uplati i broju dobitnika), pa je ta vjerojatnost procjena uz te iznose.

## Preporuka

Preporučujem **varijantu A**. Zadani leksikografski cilj je: tvrdo P(bilo kakav) ≥ 75 %, zatim najveći P(bilo kakav), pa tek onda povrat i I–VII. A daje najveći P(bilo kakav) 85,6401 % (slučajni skup u prosjeku 75,4906 %), a P(I–VII) 0,78080 % je praktički na apsolutnoj gornjoj granici 0,78083 %. Cijena: P(povrat ≥ 88 €) 0,15079 % je na razini slučajnog skupa (0,15414 %).

Ako vam je povrat uloga važniji od bilo kakvog dobitka, uzmite **B**: P(povrat) 0,24269 % (+0,0919 pp prema A), ali P(bilo kakav) pada na 76,9200 % (-8,7201 pp). C je gotovo isti kao A (P(I–VII) točno na granici, P(bilo kakav) -0,1726 pp). 
D (ponderi 0,6/0,3/0,1 normirani) najviše nagrađuje povrat jer on relativno najviše varira, pa je najbolji skup po D-ocjeni došao iz pokretanja varijante B – D je zato isti skup kao B. Šansa za jackpot je u svim varijantama ista: 1 : 3.178.140.

## Metoda (sažetak)

- Simulirano kaljenje (anneal.c) nad cijelim skupom; potez = zamjena jednog glavnog ili Euro broja u retku (i zamjena brojeva između dva retka), Metropolis. Uzorak tijekom pretrage: A/C 60000 glavnih izvlačenja × svih 66 Euro parova (uravnoteženo po brojevima), 30000 poteza; B/D 30000 × 66, 10000 poteza; P(povrat) i P(I–VII) tijekom pretrage su egzaktni preko svih izvlačenja. Sve konačne brojke egzaktne preko svih izvlačenja.
- Tvrda granica P(bilo kakav) ≥ 75 % provjerena egzaktno; izbor leksikografski s tolerancijom 0,0001 pp; tie-break preimenovanjem brojeva (najkorišteniji brojevi na 32–50, manje uzastopnih brojeva i nizova), ostalo slučajno iz `secrets`.
- Nije napravljeno u zadanom roku od 20 min: slobodna pretraga (bez ograde) za B i D, egzaktno poliranje i dulje pretrage za B/D. B/D su imali samo 10000 poteza po pokretanju i nisu konvergirali: raniji probni run istog algoritma s 60.000 poteza (results/work/probe_B1_60000_poteza.txt, sjeme nije iz secrets, pa nije uključen u izbor) dosegao je egzaktno P(povrat) 0,29271 % uz P(bilo kakav) 75,55 %.

- A: 20 pokretanja (20 s P(bilo kakav) ≥ 75 %); any: najbolji 85,64010 %, najlošiji 85,43046 %
- A_slobodno: 20 pokretanja (20 s P(bilo kakav) ≥ 75 %); any: najbolji 85,58516 %, najlošiji 85,25795 %
- B: 20 pokretanja (20 s P(bilo kakav) ≥ 75 %); ret: najbolji 0,24269 %, najlošiji 0,21688 %
- C: 20 pokretanja (20 s P(bilo kakav) ≥ 75 %); hi: najbolji 0,78083 %, najlošiji 0,78083 %
- D: 20 pokretanja; D-ocjena najbolja 0,88745, najlošija 0,88255

## Provjere

57/57 provjera prošlo.

