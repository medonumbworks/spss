# Ima li u prošlim izvlačenjima iskoristivog odstupanja?

> Prošla izvlačenja ne predviđaju buduća. Ovo je provjera je li izvlačenje pošteno (ako nije, povijest bi to pokazala); ne utječe na izbor kombinacija.

852 izvlačenja 7/35 + dopunski (2018-10-13 – 2026-12-16). H0: svako izvlačenje je slučajnih 7 od 35, dopunski slučajan među preostalih 28, izvlačenja neovisna. p-vrijednosti 1–4: Monte Carlo, 10.000 simulacija po 852 poštenih izvlačenja; 5: točna hipergeometrijska raspodjela (očekivano 1,4 pogotka).

| Test | Rezultat | p | p (Holm, 8 testova) |
|---|---|---:|---:|
| 1. frekvencije brojeva | X² = 32,70; najčešći 26 (204×), najrjeđi 5 (146×), očekivano 170,4× | 0,233 | 1,000 |
| 2. frekvencije dopunskog | X² = 36,23; očekivano 24,3× po broju | 0,366 | 1,000 |
| 3. frekvencije parova (595) | X² = 581,00 | 0,424 | 1,000 |
| 4. uzastopna izvlačenja | 1125 zajedničkih brojeva, očekivano 1.191,4 | 0,021 | 0,166 |
| 5. unaprijed: vruci (sva ranija) | 1,411 pogotka po izvlačenju (z = 0,31); 4+ pogotka 12× (očekivano 13,7, P(≥ 12) = 0,719) | 0,756 | 1,000 |
| 5. unaprijed: vruci (zadnjih 50) | 1,359 pogotka po izvlačenju (z = -1,17); 4+ pogotka 15× (očekivano 13,7, P(≥ 15) = 0,401) | 0,242 | 1,000 |
| 5. unaprijed: hladni (sva ranija) | 1,360 pogotka po izvlačenju (z = -1,13); 4+ pogotka 15× (očekivano 13,7, P(≥ 15) = 0,401) | 0,258 | 1,000 |
| 5. unaprijed: najdulje neizvuceni | 1,378 pogotka po izvlačenju (z = -0,64); 4+ pogotka 11× (očekivano 13,7, P(≥ 11) = 0,808) | 0,524 | 1,000 |

**Nakon korekcije za višestruko testiranje nijedan test nije značajan: povijest ne pokazuje odstupanje od poštenog izvlačenja, a pravila koja biraju brojeve iz povijesti nisu pogađala više od slučaja.** Prije korekcije ispod 0,05 je samo test 4 (p = 0,021); uz 8 testova to se očekuje i slučajno (nakon korekcije p = 0,166).

Krajnje optimistično (više nego što povijest dopušta): kad bi svaki broj svake kombinacije izlazio u 26,8 % izvlačenja – gornja granica 95 % za najčešći broj (26: stvarno 23,9 %) – umjesto 20 %, P(6+) po kombinaciji bila bi 0,02362 % umjesto 0,00293 %, a uz N = 122 najviše 2,881 %.
Za 60 % uz N = 122 svaki broj na listiću morao bi izlaziti u 40,3 % izvlačenja; u povijesti nijedan broj nije izlazio u više od 23,9 %.
Za pošteno izvlačenje granica je točna: P(6+) ≤ N × 197 / 6.724.520 za bilo koju metodu; za N = 122 to je 0,35741 %, a postiže se kad nikoje dvije kombinacije nemaju 5 ili više zajedničkih brojeva.
