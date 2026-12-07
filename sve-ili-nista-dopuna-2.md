# Sve ili Ništa: dopuna 2 — CSPRNG, provjera cijele datoteke i kombinacije za tekuće kolo

Datum: 7. prosinca 2026. Nadopunjuje izvještaj od 6. 11. 2026. i dopunu od 7. 12. 2026. Nije prognoza i nije savjet za uplatu.

## 0. Što je traženo i izravan odgovor

Traženo je: (a) nadopuniti što u dokumentima nedostaje; (b) iz izvlačenja pretpostaviti unutarnji CSPRNG i dati „maksimalno dobitne” kombinacije; (c) odabrati optimalan broj kombinacija.

Izravan odgovor na (b): **nije moguće, i to ne zbog ove sesije nego po definiciji.** CSPRNG (kriptografski generator) konstruiran je tako da se iz izlaza ne može rekonstruirati unutarnje stanje ni predvidjeti sljedeći izlaz; kad bi se moglo, ne bi bio CSPRNG. Najviše što se iz 635 izvlačenja *može* zaključiti o „sustavu” jest koliko je njegov izlaz blizu idealnom slučajnom izvoru — a odgovor je: statistički se od njega ne razlikuje (poglavlja 2–3). Zato nijedna kombinacija nije „dobitnija” od druge; kombinacije u poglavlju 5 odabrane su transparentno i označene kao **jednakovjerojatne**.

Napomena uz formulaciju „za Sve ili ništa i to i za Sve ili ništa”: tretiram je kao jednu igru (Hrvatska Lutrija, Sve ili Ništa, 11 od 22). Ako se mislilo na drugu, zasebnu varijantu, treba je imenovati pa ću je obraditi odvojeno.

## 1. Provjera cijele datoteke (samostalno prebrojano)

Skripta `analiza.py` učitala je `sve_ili_nista_sva_kola.csv` i potvrdila ono što dopuna navodi:

| Stavka | Nalaz |
|---|---|
| Redaka podataka | 636 |
| Potpunih kola | 635 |
| Prazan redak | 1, između 26. 6. 2026. i 28. 6. 2026. → kolo 178 (27. 6. 2026.) |
| Raspon | 1. 1. 2025. (kolo 1) do 28. 9. 2026. (kolo 271) |
| Numeracija | kolo = redni dan u godini, bez drugih rupa |
| Ponovljeno izvlačenje | 6. 12. 2025. (kolo 340) = 9. 8. 2026. (kolo 221): 1, 2, 3, 4, 6, 8, 9, 11, 16, 18, 20 |
| Komplementarni parovi | 0 (nijedno kolo nije komplement ranijeg) |

Sve se slaže s dopunom. Jedno ponavljanje na 635 kola, uz 705.432 kombinacije, očekivano je (vjerojatnost barem jednog ≈ 0,25) i nije trag ciklusa.

## 2. Prošireni testovi slučajnosti (ono što je nedostajalo)

Dopuna je imala frekvencije, paritet, preklapanje, zbroj i autokorelaciju na kašnjenju 1. Dodani su runs-test, gap-test i autokorelacija na više kašnjenja — upravo testovi koji bi *otkrili* slab ili predvidiv generator da ga ima.

**Frekvencije (očekivano 317,5; sd 12,6).** Hi-kvadrat 12,25, df = 21, **p = 0,933**. Najveće odstupanje je broj 13 (287 pojava, −2,42 sd) — unutar šuma za 22 broja.

**Runs-test (nizovi pojava/izostanaka po broju).** Prosječni z = −0,31; najveći |z| = 1,62 (< 1,96). Nijedan broj ne „ulazi u seriju” ni „bježi iz serije” — nema inercije koju bi predvidljiv generator ostavio.

**Gap-test (razmak između pojava istog broja; očekivano geometrijski, p = 0,5).** Hi-kvadrat 4,81, df = 7, **p = 0,68**. Opaženo prati teoriju (razmak 1: 3530 vs 3481; razmak 2: 1677 vs 1741; …).

**Preklapanje izvlačenja na razmaku L (teorija 5,50):**

| L | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| prosjek | 5,57 | 5,51 | 5,55 | 5,48 | 5,49 | 5,44 | 5,48 |

Sve na 5,5 — nema veze između kola ni na jednom kašnjenju do 7.

**Parovi (231 par, očekivano 151,2; sd ≈ 10,7).** Najčešći (7, 15) = 186 (+3,24 sd), najrjeđi (13, 20) = 117 (−3,19 sd). Za 231 usporedbu krajnosti od ±3,2 sd proizvede i sam šum (očekivano je vidjeti vrijednosti blizu ±3 sd).

**Zbroj 11 brojeva:** prosjek 126,59 (teorija 126,5), raspon 76–171.

Zaključak: na 635 kola nijedan test ne odstupa od modela nezavisnih, jednoliko raspoređenih izvlačenja. To je potpis ispravnog CSPRNG-a.

## 3. Zašto se „unutarnji sustav” ne može rekonstruirati (proračun informacija)

Nije stvar truda, nego količine i vrste informacije:

- **Izlaz nosi malo, i to prerađeno.** Jedno objavljeno kolo je *sortiran* skup 11 od 22 → log₂ C(22,11) = log₂ 705.432 ≈ **19,4 bita**. Sortiranje je uništilo redoslijed generiranja (log₂ 11! ≈ 25 bita po kolu kojih u zapisu nikad nije ni bilo). 635 kola = ≈ 12.300 bita ukupno, i to „probavljenog” kroz izbor-bez-ponavljanja.
- **Stanje je veliko i štićeno.** Pravilnik traži certificiran, kriptografski dovoljno snažan generator. Takvo unutarnje stanje je ≥ 128 bita, a da bi se predvidio sljedeći izlaz trebalo bi invertirati kriptografsku funkciju — posao reda 2¹²⁸⁺, što je neizvedivo bez obzira na broj kola.
- **Napadi na slabe generatore ovdje ne hvataju.** Poznati napadi (LCG, Mersenne Twister) traže *sirove, uzastopne* izlaze; selekcija 11-od-22 i sortiranje razbijaju linearnu strukturu na kojoj ti napadi počivaju. A i da je generator slab, testovi iz poglavlja 2 pokazali bi strukturu — ne pokazuju je.

Najpoštenija „pretpostavka sustava” koju podaci dopuštaju: *izlaz je nerazlučiv od idealnog nezavisnog, jednolikog uzorkivača nad C(22,11).* Takav se sustav ne da obrnuti, pa predviđanje sljedećeg kola nije moguće.

## 4. Što i dalje nije zatvoreno

- **Službena tablica utješnih dobitaka** (260 / 26 / 2,60 €) nije potvrđena na lutrija.hr. Zato povrat od ~57 % ostaje procjena; udio jackpota (17,5 % uloga, ovisi samo o 80.000 € i formatu 11/22) je siguran.
- **Više dobitnika u istom kolu** — dijeli li se 80.000 € ili svaki dobiva puni iznos: nije potvrđeno.
- **Rupa u podacima:** kola 272 (29. 9. 2026.) do 341 (7. 12. 2026.) nisu u datoteci — 70 kola. To ne mijenja zaključak (svako je kolo nezavisno), ali potpuna arhiva bila bi uredna provjera.
- **Sistemski listići** (više od 11 brojeva) nisu provjereni.

## 5. Kombinacije za tekuće kolo (7. 12. 2026. = kolo 341)

Kombinacije iz izvještaja (A, B) i dopune (listići 1–4) ciljale su ranija kola; ovdje su svježe, ponovljivo generirane za današnje kolo. **Nijedna nije vjerojatnija od bilo koje druge** kombinacije 11 od 22.

Postupak (`kombinacije.py`), bez ikakve veze s generatorom lutrije — služi samo da svatko može ponoviti izbor:

- Javna oznaka: `Sve ili nista|CSPRNG neinvertibilan|jednake sanse|2026-12-07|kolo-341|v2`
- SHA-256 oznake: `2f33b40316f58aa8dd18712a8cf42fbda7924a3ea556f8f403a89eca75be7a99`
- Iz HMAC-SHA256 toka uzima se nepristran izbor 11 od 22 (rejection sampling, bez modulo-pristranosti); odbacuje se kombinacija koja je jednaka ili komplement već prihvaćene; preklapanje listića drži se u pojasu 4–7 (samo kozmetika, razdvaja listiće, ne mijenja šansu).

| Listić | Kombinacija | Zbroj | Komplement — NE igrati uz isti listić |
|---|---|---:|---|
| 1 | 5, 6, 7, 8, 12, 15, 16, 18, 19, 20, 22 | 148 | 1, 2, 3, 4, 9, 10, 11, 13, 14, 17, 21 |
| 2 | 2, 4, 7, 8, 12, 17, 18, 19, 20, 21, 22 | 150 | 1, 3, 5, 6, 9, 10, 11, 13, 14, 15, 16 |
| 3 | 2, 3, 4, 5, 7, 10, 11, 12, 13, 17, 18 | 102 | 1, 6, 8, 9, 14, 15, 16, 19, 20, 21, 22 |
| 4 | 2, 6, 9, 10, 11, 12, 13, 15, 16, 21, 22 | 137 | 1, 3, 4, 5, 7, 8, 14, 17, 18, 19, 20 |
| 5 | 3, 4, 5, 8, 11, 12, 16, 17, 18, 20, 21 | 135 | 1, 2, 6, 7, 9, 10, 13, 14, 15, 19, 22 |
| 6 | 1, 8, 9, 10, 12, 14, 15, 17, 18, 21, 22 | 147 | 2, 3, 4, 5, 6, 7, 11, 13, 16, 19, 20 |

Nijedan par listića nisu komplementi i nijedan se ne ponavlja, pa svaki listić pokriva 2 nova dobitna izvlačenja (sebe i svoj komplement).

## 6. Optimalan broj kombinacija

- **Za novac je optimalno 0.** Očekivani rezultat svake uplate je gubitak (RTP ≈ 57 %, očekivani gubitak ≈ 0,56 € po kombinaciji od 1,30 €).
- **Ako se ipak igra, nema broja s prednošću.** Šansa na jackpot *po euru* jednaka je za 1, 4 ili 40 kombinacija; više listića znači razmjerno veću pokrivenost i razmjerno veći trošak. Jedino tvrdo pravilo: **ne igrati kombinaciju i njezin komplement** (druga uplata ne dodaje nijedno novo dobitno izvlačenje). „Kotač” koji bi jamčio utješni dobitak košta više od tog dobitka, pa nije optimalan.
- **Preporuka:** ako igraš, **1 kombinacija (listić 1)** — najmanji gubitak uz identične šanse po euru. Želiš li pokriti više izvlačenja uz isti omjer, dodaj listiće 2–4 (ukupno 4 = 5,20 €); svaki dodaje točno 2 / 705.432 pokrivenosti. Listići 5 i 6 su zamjena/alternativa.

Šanse: po listiću jackpot 2 / 705.432 = **1 : 352.716**; 4 listića zajedno pokrivaju 8 izvlačenja = **1 : 88.179** za 5,20 € (to **nije** bolja šansa po euru od jednog listića).

## Odgovorno igranje

Očekivani rezultat je gubitak dijela uloga; šansa na jackpot po kombinaciji je 1 : 352.716. Igraj samo iznos koji možeš izgubiti bez posljedica. Ovo je informativan dokument, ne savjet o klađenju. Prije uplate provjeri aktualna pravila i cjenik na lutrija.hr.

## Dodani izvori uz izračun

- Vlastita analiza datoteke: `analiza.py` (frekvencije, runs, gap, autokorelacija, parovi, ponavljanja).
- Generiranje kombinacija: `kombinacije.py` (HMAC-SHA256, nepristran izbor 11 od 22).
- Pravilnik o priređivanju lutrijskih igara (definicija i certifikacija GSB-a): https://www.zakon.hr/c/podzakonski-propis/35347/pravilnik-o-priredivanju-lutrijskih-igara-%E2%80%93-procisceni-tekst
