# Joker: povijest izvučenih brojeva (Hrvatska lutrija)

Podaci su preuzeti 20.12.2026. Zadnje izvlačenje u tablici je Loto 7 od 19.12.2026.

## Datoteke

| Datoteka | Sadržaj |
|---|---|
| `joker_povijest.xlsx` | Svi Joker brojevi. Listovi: *Svi Joker brojevi*, *Loto 6-45*, *Loto 7*, *Pokrivenost* |
| `joker_povijest.csv` | Isto kao CSV. Stupci: igra, datum, dan, kolo_lota, joker, znamenke z1–z6, napomena |
| `sva_loto_izvlacenja.csv` | Sva izvlačenja Lota 6/45 i Lota 7 iz arhive (1991.–2026.): glavni brojevi, dopunski i Joker gdje ga izvor ima |
| `sazetak.json` | Pokrivenost, rupe i neispravni zapisi u izvoru |
| `provjera.md` | Rezultati kontrola |
| `fetch_joker.py`, `provjera.py` | Preuzimanje i kontrole (standardna biblioteka Pythona i openpyxl za .xlsx) |

`kolo_lota` je redni broj izvlačenja Lota u godini, a ne redni broj kola igre Joker.
Joker ima svoje brojanje kola jer se izvlači šest dana u tjednu (vidi niže).

## Što je u tablici

| Igra | Prvi Joker | Zadnji Joker | Broj Joker brojeva |
|---|---|---|---|
| Loto 6/45 | 05.10.2014. | 17.12.2026. | 1091 |
| Loto 7 (7/35) | 05.05.2021. | 19.12.2026. | 588 |
| **Ukupno** | | | **1679** |

Izvor je www.lotteryextreme.com, i to njegove mjesečne stranice rezultata: 408 mjeseci za Loto 6/45 i
423 mjeseca za Loto 7, sve preuzete. Službena stranica www.lutrija.hr odbija svaki automatski pristup,
pa i preglednikom (zaštita Incapsula, HTTP 403). Ta zaštita nije zaobilažena.

## Čega nema i zašto

1. **Joker uz Eurojackpot.** Joker se izvlači svaki dan osim ponedjeljka: uz Loto 7 (srijeda, subota), uz
   Loto 6/45 (četvrtak, nedjelja) i uz Eurojackpot (utorak, petak). To potvrđuju redni brojevi kola iz
   vijesti: 219. kolo 2025. pada na 12.09.2025., 174. kolo 2026. na 22.07.2026., a 296. kolo 2026. na
   11.12.2026. Joker brojeve izvučene utorkom i petkom nema nijedan dostupan izvor, pa ih nema ni u tablici.
   To je oko 104 broja godišnje.
2. **Starija Loto izvlačenja.** Izvor ima ta izvlačenja, ali bez Joker broja: polje je prazno ili sadrži
   `[6]`, `A` ili `B`. To vrijedi za tri razdoblja:
   - Loto 6/45 prije 05.10.2014.;
   - cijeli Loto 7/39 (do 10.10.2018.);
   - Loto 7 (7/35) od 13.10.2018. do 01.05.2021.
3. **Dva izvlačenja Lota 6/45 kojih u izvoru uopće nema.** To su 12. kolo 2018. (između 18. i 25.03.2018.)
   i 25. kolo 2019. (između 24. i 31.03.2019.). Pretraga weba ni za jedno nije našla Joker broj.

Četiri zapisa imaju napomenu u stupcu `napomena`:

| Igra | Datum | Joker | Napomena |
|---|---|---|---|
| Loto 7 | 17.08.2022. | 594507 | Glavni brojevi u izvoru su neispravni (stoji „1018“), a Joker je uredan |
| Loto 6/45 | 06.07.2023. | 457378 | Polje Joker u izvoru je prazno, a broj stoji na mjestu dopunskog broja. **Vjerojatno je to Joker, ali nije potvrđeno** |
| Loto 7 | 16.11.2024. | 031326 | Glavnih brojeva u izvoru nema. Joker je isti i na stranici tog izvlačenja |
| Loto 6/45 | 17.11.2024. | 684575 | Glavnih brojeva u izvoru nema. Joker je isti i na stranici tog izvlačenja |

## Provjere (`provjera.md`)

- **Neovisni izvori:** 2 od 2 se slažu. Loto 6/45 od 15.11.2026. ima Joker 409262 (infodanas.com.hr), a
  Loto 7 od 22.07.2026. Joker 924751 (Novi list, 174. kolo igre Joker).
- **Eurojackpot dani:** tri Joker broja izvučena uz Eurojackpot, nađena u vijestima (840058, 492110 i
  358869), nisu u Loto tablici, kako i treba.
- **Stranice pojedinih izvlačenja:** u uzorku od 24 izvlačenja od 2023. nadalje 18 je isto kao na mjesečnoj
  stranici, nijedno nije različito, a za 6 stranica ne postoji. Ovo je isti izvor kao i ostatak tablice.
- **Dani izvlačenja:** sva izvlačenja su na uobičajene dane. Redni brojevi kola nemaju rupa osim dvije
  gore navedene.
- **Ponovljeni brojevi:** dva Joker broja pojavljuju se dvaput (813996 i 658403), svaki put u različitim
  igrama i godinama. Slučajno bi se očekivalo oko 1,4 takva para.
- **Znamenke:** jednoliko su raspoređene po svih šest mjesta. Nijedan hi-kvadrat test nema p < 0,001.

## Ponovno pokretanje

```
python3 -I joker/fetch_joker.py      # prvi put ~20 min; zatim samo zadnja dva mjeseca (cache u joker/build/)
python3 -I joker/provjera.py
```
