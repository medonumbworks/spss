# l6 – Loto 6 (6 od 45 + dopunski), izvlačenje u nedjelju 20.12.2026.

Isti postupak kao u `l7` (pravila `BEZ_SUSJEDNIH = True`, `MAX_ZAJEDNICKIH = 3`, leksikografska
optimizacija 5+ → 4+ → bilo koji), prilagođen igri 6/45. Program slaže N jednostavnih kombinacija i sve
vjerojatnosti računa **točno**, preko svih 8.145.060 glavnih izvlačenja × 39 dopunskih = 317.657.340
jednako vjerojatnih ishoda. Razredi dobitaka: 6, 5+1, 5, 4, 3 (dopunski razlikuje samo 5+1 od 5).

## Pokretanje

Potrebno: Python 3.8+ (samo standardna biblioteka) i gcc s OpenMP-om. C program se prevodi sam
(`gcc -O3 -march=native -fopenmp`) u `build/`.

1. `python3 l6.py` – ako `config.py` ne postoji ili N, CIJENA i BUDZET_EUR nisu upisani, napravi
   predloške (`config.py`, `prizes.csv`, `played.txt`), ispiše što treba upisati i stane.
2. Upišite u `config.py`: `N`, `CIJENA` (cijena jedne kombinacije u EUR, s uplatnog mjesta) i
   `BUDZET_EUR`. Ostalo ima zadane vrijednosti: `PRAG_VELIKI = 10000`, `BEZ_SUSJEDNIH = True`,
   `MAX_ZAJEDNICKIH = 3` (0–5). Sadašnji `config.py`: N = 200, CIJENA = 0,25, BUDZET_EUR = 50 –
   cijena je izvedena iz zadatka (50 EUR za 200 kombinacija) i **nije provjerena** na lutrija.hr; ako je
   stvarna cijena veća, 200 × CIJENA > 50 i program ne generira ništa.
3. Neobavezno:
   - `prizes.csv` (`razred,iznos_eur`): prosjek stvarnih isplata zadnjih 10 izvlačenja po razredu,
     za razred 6 trenutni jackpot. Bez iznosa se preskače sve što o njima ovisi.
   - `played.txt`: već uplaćene kombinacije za isto izvlačenje, jedna po retku (`3 11 19 27 36 44`).
   - `history.csv`: prošla izvlačenja (`datum,b1,...,b6,dopunski`), samo za informativni backtest.
     `python3 -I fetch_history.py` ga preuzme s www.lotteryextreme.com (mjesec po mjesec od 1991.);
     neispravni zapisi izvora se izbacuju i ispisuju, ništa se ne popravlja.
   - `kandidati.txt`: dodatni početni skupovi (po N redaka, skupovi odvojeni praznim retkom, `#` je
     komentar), npr. iz `konstrukcija.py`. Svaki koji zadovoljava pravila dorađuje se kao i pokretanja
     SA i natječe se s njima ravnopravno; bira se samo po točnim vjerojatnostima.
4. `python3 l6.py` – najprije provjera budžeta (N × CIJENA > BUDZET_EUR ⇒ stop, ništa se ne
   generira), zatim testovi evaluatora, optimizacija i usporedbe; izlaz `kombinacije.xlsx` i `report.md`.
5. Nakon izvlačenja: `python3 check.py 6 16 23 28 39 40 24` (6 brojeva i dopunski; bez argumenata
   pita) – za svaku kombinaciju iz `played.txt` i `kombinacije.xlsx` ispiše pogotke, razred i dobitak.

### Dodatnih 300 uz uplaćenih 200 (`dodatnih300/`)

`python3 l6.py --dir dodatnih300` – ista logika, ulazi i izlazi u tom direktoriju. `played.txt` sadrži
200 kombinacija iz `kombinacije.xlsx` (commit 387b9b9) kao već uplaćene i fiksne; novih 300 optimizira
se kao dopuna portfelju od 500 (nijedna nova nije jednaka uplaćenoj). „Max dobitak”: `BEZ_SUSJEDNIH =
False`, `MAX_ZAJEDNICKIH = 5`, jer pravila ne podižu nijednu vjerojatnost, a kod 200 su koštala P(4+).
`BUDZET_EUR = 75` nije zadan nego uzet kao 300 × 0,25 (cijena i dalje nije provjerena). `report.md`
ima i tablicu portfelja (samo uplaćene / uplaćene + nove / uplaćene + slučajne nove / granica).
Nakon izvlačenja: `python3 check.py 6 16 23 28 39 40 24 --dir dodatnih300` provjeri svih 500.

### Izbor N od zadanih kombinacija (`izbor.py`, `izbor100/`)

`python3 izbor.py --dir izbor100 --iz dodatnih300/kombinacije.xlsx` – iz zadanih kombinacija (ovdje
300) izdvaja N (`config.py` u `izbor100/`: N = 100) koje uz `played.txt` (200 iz 387b9b9) daju najveće
vjerojatnosti, leksikografski 5+ → 4+ → bilo koji. Pretraga (treba `numpy`) drži točne brojače
pokrivenosti za svih 8.145.060 izvlačenja: pohlepni početak i slučajni počeci (seedovi iz `secrets`),
svaki dorađen zamjenama „izbaci jednu, ubaci jednu” dok ima poboljšanja; 20 pokretanja, konačne
brojke računa C evaluator i moraju se slagati s brojačima. Usporedbe: uplaćene + slučajno izabranih N
od kandidata, uplaćene + N novih slučajnih, samo uplaćene, uplaćene + svi kandidati, gornja granica.
`BEZ_SUSJEDNIH` i `MAX_ZAJEDNICKIH` vrijede kao ograničenja izbora. Nakon izvlačenja:
`python3 check.py ... --dir izbor100` (played.txt + izabranih 100).

### Konačni popis: uplaćenih 200 + izabranih 100 (`konacno.py`, `konacno/`)

`python3 konacno.py --played izbor100/played.txt --nove izbor100/kombinacije.xlsx --dir konacno` –
jedna tablica `konacno/kombinacije.xlsx` (list „kombinacije”, bez formula): br 1–200 su uplaćene
(status „odigrana”, istim redom kao u `kombinacije.xlsx`), br 201–300 izabrane (status „za uplatu”);
`max_zajednickih` se računa unutar svih 300. Cijena se čita iz `config.py` uz `--nove` (ili `--config`).
`konacno/report.md` daje točne vjerojatnosti svih 300 (C evaluator, iz zapisane datoteke). Nakon
izvlačenja: `python3 check.py ... --dir konacno` provjeri svih 300.

### Puni sustavi i Joker (`sustav.py`, `sustav.c`, `sustav50/`)

`python3 sustav.py --dir sustav50` – N punih sustava od K brojeva (`config.py`: N = 50, K = 7, dakle 350
kombinacija) i JOKER_N Joker brojeva, kad ništa nije uplaćeno. Za puni sustav S neka kombinacija ima ≥ k
pogodaka točno kad je |izvlačenje ∩ S| ≥ k, pa `sustav.c` broji 5+, 4+ i 3+ točno po svih 8.145.060
izvlačenja. Pretraga: 20 pokretanja (seedovi iz `secrets`), kaljenje na točnim parnim preklapanjima pa
lokalna pretraga s točnim brojačima, leksikografski 5+ → 4+ → bilo koji; konačne brojke računa `l6eval`
na razvijenim kombinacijama i moraju se slagati s brojačima. Usporedbe: slučajni sustavi, isti broj
zasebnih slučajnih kombinacija, gornje granice. Joker: na svakom od 6 mjesta svaka znamenka najviše
jednom (pravila Jokera nisu provjerena; `CIJENA_JOKER = None` = nepoznata cijena). Izlaz:
`kombinacije.xlsx` s listovima „sustavi”, „kombinacije” (350, stupac `sustav`) i „joker”, te `report.md`.
Nakon izvlačenja: `python3 check.py 6 16 23 28 39 40 24 --dir sustav50 --joker 252878`.

### 16 jednostavnih kombinacija, ništa uplaćeno (`jednostavnih16/`, `konstrukcija.py`)

`python3 konstrukcija.py --dir jednostavnih16 && python3 l6.py --dir jednostavnih16` – N = 16, CIJENA =
0,25 (nije provjerena), `BUDZET_EUR = 4` (nije zadan: 16 × 0,25), `BEZ_SUSJEDNIH = True` (bez troška,
preimenovanjem), `MAX_ZAJEDNICKIH = 5`. Kod 16 kombinacija P(5+) i P(4+) dosežu granicu čim svaki par
dijeli najviše 1 broj, pa se sve odlučuje na P(bilo koji). `konstrukcija.py` iz uključivanja-isključivanja
slaže strukturu K7 + K9 (7 kombinacija od kojih svaki par dijeli svoj broj + 9 kombinacija s 6 brojeva
po 3 puta; svih 45 brojeva, 57 parova sa zajedničkim brojem, 113 „pravih trokuta”) u dvije varijante i
zapisuje ih u `kandidati.txt`; u pokusima ni 30.000 koraka točnog kaljenja iz rezultata SA nije došlo do
nje. Nakon izvlačenja: `python3 check.py 6 16 23 28 39 40 24 --dir jednostavnih16`.

Testovi: `python3 tests.py` (nekoliko minuta). Izlazni kodovi `l6.py`: 0 gotovo, 2 treba upisati ili
ispraviti ulaz, 3 budžet premašen, 4 C evaluator se ne može pokrenuti, 5 test ili provjera nije prošla.

## Postupak

- **Činjenice** (provjeravaju se, ne pretpostavljaju): sve kombinacije jednako su vjerojatne;
  P(6) = N/8.145.060 za N različitih kombinacija; očekivani povrat po euru ne ovisi o metodi;
  dvije kombinacije mogu obje imati 5+ samo ako dijele ≥ 4 broja, a 4+ samo ako dijele ≥ 2. Zato su uz
  `MAX_ZAJEDNICKIH ≤ 3` P(5+) i P(5+1 ili bolje) automatski na gornjoj granici (to nije rezultat
  optimizacije), a stvarno se optimiziraju P(4+) i zatim P(bilo koji dobitak = 3+).
- **Evaluator** (`l6eval.c`): 64-bitne maske, `__builtin_popcountll`, OpenMP; za svako izvlačenje i
  svaki dopunski razred svake kombinacije i ukupni dobitak. Neovisno se provjerava u `tests.py`
  drugim algoritmom (Vennove regije) i kombinatornim formulama.
- **Pravila**: 6 različitih brojeva 1–45, bez duplikata (ni s `played.txt`); `BEZ_SUSJEDNIH` – nijedna
  nova kombinacija nema dva uzastopna broja; `MAX_ZAJEDNICKIH` – najviše toliko zajedničkih brojeva
  između dviju kombinacija, i prema `played.txt`. Drugih pravila nema; koristi se cijeli raspon 1–45.
- **Optimizacija**: početni skup koristi svaki broj N·6/45 puta (±1) i kaljen je na kazni parova
  (preklapanje 4+ do drugog reda = 36 × parova s 2 zajednička + 369 × parova s 3 zajednička); zatim
  simulirano kaljenje cijelog skupa u C-u (potez = zamjena jednog broja u jednoj kombinaciji, brojač
  pokrivenosti po izvlačenju). Preklapanje za 5+ računa se točno, za 4+ i „bilo koji” na uzorku od
  8.142.848 izvlačenja (99,97 % svih); konačne brojke su uvijek točne. 20 pokretanja sa seedovima iz
  `secrets`; među jednako dobrima (razlika < 0,0001 pp) bira `secrets`.
- **Dorada** (do N = 50; `sustav.c`, način `refine`, K = 6): svako pokretanje i svaki skup iz
  `kandidati.txt` dorađuje se kaljenjem s točnim brojačima svih 8.145.060 izvlačenja. Potez koji
  popravlja 5+ ili 4+ uzima se odmah; među zamjenama koje ih ne mijenjaju bira se toplinskom kupelji po
  promjeni broja izvlačenja s 3+ (250 koraka po kombinaciji, T od 500 do 5). Pamti se najbolje stanje,
  zatim slijedi leksikografsko poliranje dok ima poboljšanja. Predviđena promjena svakog poteza mora
  biti jednaka stvarnoj, a brojači se na kraju prebroje ispočetka; uplaćene kombinacije su fiksne.
- **BEZ_SUSJEDNIH preimenovanjem** (kad `played.txt` nema kombinacija): izvlačenje je simetrično na
  svaku permutaciju brojeva 1–45, pa vjerojatnosti ovise samo o tome kako se kombinacije preklapaju.
  Najbolji skup traži se bez pravila, a zatim se brojevi preimenuju (Hamiltonov put u komplementu grafa
  „u istoj kombinaciji”, slučajnost iz `secrets`) tako da nijedna kombinacija nema dva uzastopna broja.
  Iste vjerojatnosti provjeravaju se točnim prebrojavanjem; trošak pravila je tada točno 0. Ako takvo
  preimenovanje ne postoji (gusti skupovi), pretraga se ponavlja s pravilom, a trošak je razlika.
- **Usporedbe**: prosjek 20 slučajnih skupova od N kombinacija istim evaluatorom; gornja granica
  min(1, N × P po kombinaciji); svaki rezultat mora biti ≤ granice i ≥ prosjeka slučajnih, inače greška.
  Trošak svakog pravila: isti postupak bez tog pravila, razlika u postotnim bodovima.
- P(povrat) i P(≥ PRAG_VELIKI) su procjene, jer su stvarni iznosi parimutuelni. Backtest na prošlim
  izvlačenjima je samo informativan i ne utječe na izbor.
