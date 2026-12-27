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
