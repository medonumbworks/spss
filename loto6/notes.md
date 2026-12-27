# Bilješke – Loto 6, 20 kombinacija

## Podaci i pravila
- 309 kola s potpunim dobicima (2024-01-04 … 2026-12-24), 1.339 kola samo s brojevima (od 2010.).
- Podjela fonda 7:3:5 (vrste 3:4:5) potvrđena u svakom kolu na cent; prazna "petica" prelazi u "četvorku" (8/7).
- 5+1 = max(7.000, zbroj u od zadnjeg dobitka) – slaže se na cent u svim provjerljivim slučajevima (`results/jackpot.txt`); fond "šestice" raste 4u po kolu (4 dobitka: omjer 4,0000; 4,0000; 4,0000; 4,0467).
- Od 1.11.2026. u fondu šestice skupljeno je 64.104 EUR (15 kola) → vrijedi jamstvo 150.000 EUR. Od 10.12. u fondu 5+1 4.483 EUR (4 kola) → vrijedi pod 7.000 EUR.
- S ≈ 178·u kombinacija po kolu.

## Odluke
- Kriterij 1 broji i dijeljenje: 150.000 na dva dobitnika = 75.000 < 100.000, pa vrijedi samo ako smo jedini.
- Preklapanje ≤ 1 broj između svaka dva listića: dokazani maksimum za 4+, 5+, 5+1 (dva listića mogu oba imati ≥4 pogotka u istom kolu samo ako dijele ≥2 broja).
- Kriterij 3 mjeri se kao očekivani neto po dobitnoj kombinaciji (broj dobitnih kombinacija je konstanta), jer doslovno E[neto | dobitak] nagrađuje rjeđe dobivanje; izvještava se i doslovno.

## Neuspjele ili odbačene ideje
- Fizička pristranost: ništa iskoristivo (results/bias_*.txt).
- Hladni/vrući/zakašnjeli/šuma/oblici: ništa (results/predictors.txt, shapes.txt); slučajna šuma lošija od slučaja (z=-2,99).
- Rešetka listića, desetice, završne znamenke, parnost u modelu popularnosti: pogoršavaju predviđanje izvan uzorka.
- Prvi optimizator (samo zamjena po jednog listića u točnoj fazi) pao je na maloj lutriji 3 od 5; dodan je "ruši i ponovno gradi" s točnim brojanjem → 5 od 5.

## Pretpostavke
- Nema odgovora lutrija.hr; pravila iz sekundarnih izvora označena su T u sources/sources.md.
- opt2.c: prva verzija vraćala je skupove s preklapanjem (spremljen poredak prije miješanja); otkrio je to rezultat iznad dokazane granice; ispravljeno, dodana provjera preklapanja, 4 neispravna zapisa izbrisana iz results.json
- Kalibracija na neviđenim kolima (results/slope.txt): vrsta 3 nagib 1,03 ± 0,02, vrsta 4 1,03 ± 0,04, vrsta 5 0,74 ± 0,10 → razlike za peticu stisnute na potenciju 0,74, za točnu kombinaciju 0,6 (pretpostavka). Tablice i pretraga ponovljene (tag T).
- Test po polovicama (results/splithalf.txt): dobitak u očekivanoj isplati zadržava 90–92 % na drugoj polovici kola.
- Izbjegavanje brojeva iz zadnjeg kola: −0,020 po broju u vrsti 3 (t = −4,6), 0 od 308 pomaka jednako jako → brojevi zadnjeg kola dobivaju težinu −0,045 ± 0,012.
- "Jednako" na kriteriju 3 = očekivani neto najviše 0,3 % ispod najboljeg nađenog (to je manje od razlike koju model može razlučiti: sd po modelima 1,8 %, upareni sd 0,1–0,2 %); unutar toga bira se najveća šansa za bilo koji dobitak.
- Kriterij 1: skup s najmanje popularnim kombinacijama bez uvjeta preklapanja ima P(sam | šestica) 0,9837, plan 0,982 (razlika 0,17 %, manja od nesigurnosti modela 0,25 %) → smatra se jednakim; zadržava se preklapanje ≤ 1 zbog kriterija 2.
- Doslovni E[neto | dobitak] najveći je za podskup projektivne ravnine (5,99 prema 5,88 EUR), ali samo zato što rjeđe dobiva pri istom ukupnom povratu → ne koristi se.
- 60 s po sjemenu; sjeme iz `secrets` (results/seeds_T.txt).
- sa.c na maloj lutriji: prvi test 4 od 13 nije dao rezultat jer su vrijednosti bile 8 puta raspršenije od stvarnih pa cijena beta (u EUR) nije bila dovoljna; s raspršenošću kao u stvarnoj tablici 6 od 6 točno (results/test_sa.txt)
- Recenzija 1 (nova, samo zadatak + plan + izvori): kombinacije i sve točne šanse potvrđene. Ispravljeno: rečenica o Jokeru (šansa, ne iznos), jackpot za nulu uz dijeljenje 1,69/1,86 mil., čekanje 48 % i 68 kola (32 kola bez dobitnika, ne 33), 120 simulacija → 42 %, LNS 0,2–0,4 %, oznake [I]→[P] za rekonstruirane fondove, navedene izostavljene kombinacije. Primjedba o 7/60 bila je pogrešno shvaćena (polja kola sreće, ne učestalost), ali izvor je nedostajao → dodani L18–L21.
- Zadnji krug (T4): 8 sjemena x 3 početka x 60 s, najbolji F 2,29250 < plan 2,29278 → stop.
- Recenzija 2 (nova): kombinacije, točne šanse i preporuka potvrđene. Ispravljeno: 1,26 mil. je jackpot za nulu bez poreza i dijeljenja (1.257.654 EUR), a ne iznos nakon poreza; sporedna tablica koristi nezaokruženi 0,982134; oznake [D]/[I] u sažetku i uz stupac slučajnih; čekanje na 200.000 EUR spomenuto u sažetku.
- Recenzija 3 (nova, zadnja): nijedna pogreška koja mijenja broj ili zaključak; dvije preširoke formulacije o dokazanim granicama ispravljene.
- Novi zadatak 27.12.: 24 + sistem 7, cilj prva tri razreda → s7/ (plan.txt, IZVJESTAJ.md, check.py).
