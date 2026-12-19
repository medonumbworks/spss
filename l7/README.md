# l7 – Loto 7 (7 od 35 + dopunski), izvlačenje u subotu 19.12.2026.

Program slaže N jednostavnih kombinacija i sve vjerojatnosti računa **točno**, preko svih
6.724.520 glavnih izvlačenja × 28 dopunskih = 188.286.560 jednako vjerojatnih ishoda.
Ništa se ne tvrdi napamet: svaka brojka u izvještaju dolazi iz C evaluatora, a evaluator se
pri svakom pokretanju provjerava na zadanim brojevima jedne kombinacije.

## Pokretanje

Potrebno: Python 3.8+ (samo standardna biblioteka) i gcc s OpenMP-om (Linux; na macOS-u gcc iz
Homebrewa, npr. `CC=gcc-14 python3 l7.py`; na Windowsima WSL). C program se prevodi sam
(`gcc -O3 -march=native -fopenmp`) u `build/`.

1. `python3 l7.py` – ako `config.py` ne postoji ili N i BUDZET_EUR nisu upisani, napravi predloške
   (`config.py`, `prizes.csv`, `played.txt`), ispiše što treba upisati i stane.
2. Upišite u `config.py`: `N` (broj novih kombinacija) i `BUDZET_EUR`. Ostalo ima zadane vrijednosti:
   `CIJENA = 1.0`, `PRAG_VELIKI = 10000`, `BEZ_SUSJEDNIH = True`, `MAX_ZAJEDNICKIH = 3`.
3. Neobavezno:
   - `prizes.csv` (`razred,iznos_eur`): prosjek stvarnih isplata zadnjih 10 izvlačenja po razredu,
     za razred 7 trenutni jackpot. Bez iznosa se preskače sve što o njima ovisi.
   - `played.txt`: već uplaćene kombinacije za isto izvlačenje, jedna po retku (`1 5 9 14 22 30 35`).
   - `history.csv`: prošla izvlačenja (`datum,b1,...,b7,dopunski`), samo za informativni backtest.
4. `python3 l7.py` – najprije provjera budžeta (N × CIJENA > BUDZET_EUR ⇒ stop, ništa se ne
   generira), zatim testovi evaluatora, optimizacija i usporedbe; izlaz `kombinacije.xlsx` i `report.md`.
5. Nakon izvlačenja: `python3 check.py 3 8 15 21 27 30 34 11` (7 brojeva i dopunski; bez argumenata
   pita) – za svaku kombinaciju iz `played.txt` i `kombinacije.xlsx` ispiše pogotke, razred i dobitak.

6. Prošla izvlačenja (samo informativno): `python3 -I fetch_history.py --payouts payouts.csv` preuzme
   arhivu (www.lotteryextreme.com, mjesec po mjesec od 1991.; lutrija.hr ne dopušta automatsko
   preuzimanje) i zapiše `history.csv` samo s igrom 7/35 + dopunski (od 13.10.2018.; ranija izvlačenja
   su stara igra 7/39) – neispravni zapisi izvora se izbacuju i ispisuju, ništa se ne popravlja.
   `python3 backtest.py` zatim testira **postojeće** kombinacije iz `kombinacije.xlsx` (ne mijenja ih)
   na tim izvlačenjima i zapiše `backtest.md`: stvarni rezultat, točno očekivanje za taj skup (C evaluator,
   uz z-vrijednost), prosjek 20 slučajnih skupova i, gdje izvor ima isplate po izvlačenju, novac.
   Prošla izvlačenja ne predviđaju buduća; backtest ne utječe na izbor kombinacija.
7. `python3 history_tests.py` provjeri je li povijest u skladu s poštenim izvlačenjem (frekvencije brojeva,
   dopunskog i parova, ovisnost uzastopnih izvlačenja – Monte Carlo p-vrijednosti; test unaprijed za
   pravila „vrući / hladni / najdulje neizvučeni” – točna hipergeometrijska raspodjela; Holmova korekcija)
   i izračuna najoptimističniji scenarij koji povijest dopušta. Izlaz `analiza.md`.

Testovi: `python3 tests.py` (oko 1–2 minute). Izlazni kodovi `l7.py`: 0 gotovo, 2 treba upisati ili
ispraviti ulaz, 3 budžet premašen, 4 C evaluator se ne može pokrenuti, 5 test ili provjera nije prošla.

## Postupak

- **Činjenice** (provjeravaju se, ne pretpostavljaju): sve kombinacije jednako su vjerojatne;
  P(7) = N/6.724.520 za N različitih kombinacija; očekivani povrat po euru ne ovisi o metodi;
  dvije kombinacije mogu obje imati 6+ samo ako dijele ≥ 5 brojeva, a 5+ samo ako dijele ≥ 3, pa je
  „6+1 ili bolje” za svaki skup s ≤ 4 zajednička broja na gornjoj granici (to nije rezultat optimizacije).
- **Evaluator** (`l7eval.c`): 64-bitne maske, `__builtin_popcountll`, OpenMP; za svako izvlačenje i
  svaki dopunski razred svake kombinacije i ukupni dobitak. Neovisno se provjerava u `tests.py`
  drugim algoritmom (Vennove regije) i kombinatornim formulama.
- **Pravila**: 7 različitih brojeva 1–35, bez duplikata (ni s `played.txt`); `BEZ_SUSJEDNIH` – nijedna
  nova kombinacija nema dva uzastopna broja; `MAX_ZAJEDNICKIH` – najviše toliko zajedničkih brojeva
  između dviju kombinacija, i prema `played.txt`. Drugih pravila nema; koristi se cijeli raspon 1–35.
- **Optimizacija**: početni skup koristi svaki broj N·7/35 puta (±1), a parovi dijele što manje brojeva;
  zatim simulirano kaljenje cijelog skupa u C-u (potez = zamjena jednog broja u jednoj kombinaciji,
  brojač pokrivenosti po izvlačenju). Cilj je leksikografski: P(5+), zatim P(4+), zatim P(bilo koji).
  Preklapanje za 5+ računa se točno (preko svih izvlačenja), za 4+ i „bilo koji” na uzorku od
  1.048.576 izvlačenja; konačne brojke su uvijek točne. Uplaćene kombinacije ulaze kao fiksne, pa nove
  dopunjuju portfelj. 20 pokretanja s različitim seedovima iz `secrets` (C koristi xoshiro256** sa
  sjemenom iz `secrets`); među jednako dobrima (razlika < 0,0001 pp) bira `secrets`.
- **Usporedbe**: prosjek 20 slučajnih skupova od N kombinacija istim evaluatorom; gornja granica
  min(1, N × P po kombinaciji); svaki rezultat mora biti ≤ granice i ≥ prosjeka slučajnih, inače greška.
  Trošak svakog pravila: isti postupak bez tog pravila, razlika u postotnim bodovima.
- P(povrat) i P(≥ PRAG_VELIKI) su procjene, jer su stvarni iznosi parimutuelni.

Ograničenje: s oba pravila uključena postupak pouzdano nalazi valjan skup do otprilike N = 250; za veći N
može javiti da pravila nije uspio zadovoljiti i tada ništa ne generira. Podržano je najviše N = 1000.
