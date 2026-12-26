# notes.md — odluke, pretpostavke i odbačene ideje (radni dnevnik)

Rad počeo: 2026-12-26 07:18 UTC. Cijeli posao je u mapi `loto7/` jer je ostatak repozitorija nevezan projekt (CryptoPulse).

## Odluke i nalazi

- 07:20 lutrija.hr vraća Incapsula 403 (zaštita od automatskog pristupa) -> prema uputi ne zaobilazim, sve što traži tu stranicu vodim kao "nije izravno provjereno".
- 07:22 studenac.hr, lotostatistika.com.hr, geek.hr, hrk.hr, casino.hr, docplayer.rs ... nisu na popisu dopuštenih adresa ove sesije -> sadržaj čitan samo kroz alat za pretraživanje (oznaka T u sources.md).
- LotteryExtreme (robots.txt dopušta sve osim /info/) daje sva kola od 13.10.2018. (856) i stranice s dobitnicima unatrag oko 2+ godine. Skidanje s pauzom 1,2 s.
- Popravljena dva oštećena zapisa (17.8.2022., 16.11.2024.) iz drugog izvora.
- Podjela fonda potvrđena na svakom kolu: 13/3/10/3/14/7 za 6, 5+1, 5, 4+1, 4, 3+1; prazna vrsta 6 prelazi u 5+1.
- 6+1: fond_t = max(50.000, prijenos + 10u) + višak jackpota; potvrđeno na 14 isplata, najveća razlika 1,59 EUR.
- Jackpot: raste 36 % fonda po kolu (4 % ide u pričuvu), isplata = min(2M, max(1M, akumulirano)).
- Prodaja: fond (bez 0+1) = 0,495 x prodaja - isplate 0+1; 0,495 = 55 % od osnovice, osnovica = 90 % uplate. Test cijelih brojeva na 24 kola s jednim dobitnikom šestice: 87,5 % unutar zaokruživanja (slučajno bi bilo oko 15 %).
- 08:50 Nastavak nakon sažimanja konteksta; TASK.md ponovno pročitan.
- Porez: čl. 18. Zakona o igrama na sreću pročitan izravno (NN 72/2025, članak 937, i zakon.hr): 10 % iznad 100 do 1.500, 15 % iznad 1.500 do 4.000, 20 % iznad 4.000 do 70.000, 30 % iznad 70.000 EUR; osnovica = pojedinačni dobitak. Razredi se primjenjuju progresivno (sekundarni izvori, T).
- Novo pravilo fonda otkriveno i provjereno: ako bi viša vrsta platila manje od niže, fondovi se spajaju (6 i 5+1: 22.6.2024., 23.11.2024.; 4+1 i 4: 17.5.2025., 8.7.2026.). Nakon toga je podjela fonda točna na najviše 0,015 EUR po dobitniku u svih 300 kola.
- Popularnost: unakrsna provjera (3 dijela, 300 kola). Samo težine brojeva: -11110,9; + razmaci susjednih brojeva: -10692,5; + udaljenosti svih parova 1-21: -10626,6 (najbolje, odabrano). Raspored listića 5/6/7/8 stupaca, zbroj, par/nepar, nizovi: bez poboljšanja -> odbačeno.
- Anomalija ponavljanja (>=3 zajednička broja u uzastopnim kolima): 68 od 855, očekivano 106,7, p = 1,4e-5; postoji u svakoj godini i u obje polovice; provjera na 7/39 i 6/45 u tijeku.
- Broj nedobitnih listića po kolu: Bayes iz 23 dobitnika Druge šanse i 19 dobitnika 7/6+1: medijan 48 tis. (90 %: 36-62 tis.). Podaci o dobitnicima tek slabo podupiru izbor po listiću (Bayesov faktor 2-3,5); glavni oslonac je tekst pravila (T).
- 09:15 (lokalno) Drugi nastavak nakon sažimanja; TASK.md ponovno pročitan.
- Bootstrap popularnosti: 3 od 4 radnika srušena zbog memorije (OOM); 23 ponovna uzorkovanja + puni model su potpuni (svaka datoteka se zapisuje atomski). 23 je dovoljno za standardnu pogrešku (±15 %). Puni model doveden do konvergencije (gubitak 10518,81; najveća promjena težine 0,02).
- Provjera na izdvojenim kolima (3 dijela): nagib opaženo/predviđeno 0,95-1,04 u svim vrstama; najnepopularnijih 3 % kola: predviđeno 0,62/0,68/0,76, opaženo 0,66/0,69/0,75 (vrste 5, 4+1, 4) -> model se smije koristiti i na rubu.
- Jače stezanje (tau 0,1; taub 0,05) namjerno odabrano: "shrink hard"; prosjek 24 modela kažnjava kombinacije koje izgledaju nepopularno samo zbog šuma.
- Vrući/hladni/zakašnjeli/Markov/logistička regresija/boosting/šuma: hodajuća provjera na 556 kola, najbolji z = +1,09 (šuma), najbolji od 13 ostalih +0,29 -> odbačeno.
- Joker: zasebna igra uz dodatnu uplatu (oko 0,60 EUR prema iznosima listića u vijestima, T) -> nije dio 30 EUR, nije uključen.
- Isključene kombinacije (src/exclude.py): blizina prošlih dobitnih, pravilni uzorci; 16,9 % svih.
- Gornja granica (LP po svih 6,7 mil. kombinacija, generiranje stupaca): zbroj P(6+1 >= 50.000) <= 29,762e-6, zbroj neto <= 16,064 EUR za 30 dopuštenih kombinacija s presjekom <= 2.
- Jednakost planova: kriterij 1 unutar 0,1 % od P(>=50.000), kriterij 3 unutar 1 %; standardna pogreška razlika je manja (±0,02-0,05 EUR; ±0,02e-6).
- 11:18 UTC **Ispravak korisnika: 40 kombinacija umjesto 30, rok pola sata.** Pretraga za 30 prekinuta (rezultati ostaju u results.json); sve se ponovno računa za 40. Usporedba: 40 slučajnih kombinacija na četiri listića po deset.
- Pretraga orbita ciklične grupe (simetrija): za čisti P(bilo koji dobitak) dostiže slučajnu pretragu (red 5: 95,56 % za 30 kombinacija), ali uz neto vrijednost je lošija (F 376-381 prema 387) -> odbačeno.
- Cjelobrojni program (HiGHS, 600 s, 6.643 stupca) nije našao dopušten skup -> odbačeno; LP s rezovima daje samo gornju granicu.
- Zamjenska mjera (parovi + trojke) umjesto točnog brojanja u kaljenju: pogreška 0,04-0,1 mil. ishoda; svaki se skup na kraju točno prebroji. Linearna zamjena bila je iskoristiva (optimizator je našao skupove s lažno dobrom vrijednošću) -> kvadratna, ponovno umjerena nakon svakog kruga.
- Glavni optimizator (ann3) provjeren na malim lutrijama s iscrpnim pretraživanjem: 3 od 3 prolazi (results/test_ann3.txt).
- Pravilo "najviše 2 broja iz zadnjeg kola" (anomalija ponavljanja): uz istu pretragu 97,944 % prema 97,947 % -> besplatno, primijenjeno za večeras.
- Sjemena završne pretrage dolaze iz kriptografskog generatora (`secrets`), pa ponavljanje postupka daje drugi skup iste kvalitete.
- Pravilnik lutrije.hr i dalje nedostupan (Incapsula); blagdanska promocija za Loto 7 nije nađena (S26).
- Završna pretraga za 40: ann3 iz slučajnih početaka i dorade ustalio se na 0,97944-0,97948; točno kaljenje (od najboljeg i od slučajnog početka) i puna okolina ne nalaze bolje -> stani (treće pravilo zaustavljanja). Puna okolina potvrđuje: nijedna zamjena jedne kombinacije ne poboljšava skup uz iste pragove.
- Pragovi za 40: zbroj w1 >= 38,64 (najbolje nađeno 38,787, dokazana granica 39,434), zbroj neto >= 19,77 (najbolje 19,966, granica 21,019).
- Recenzija 1. krug: sve brojke potvrđene; jedna greška u zaključku (nedostajao redak za 6.1.2027., koji je po točkastoj procjeni 2,3 % ispred večerašnjeg kola). Ispravljeno: dva kola su jednaka unutar pogreške prognoze, neto 28,73 i 28,77 EUR; večeras zbog poznatog stanja fondova.
- 6+1 kanal točno izračunat i u Pythonu bez uzorkovanja (src/exact61.py): 3,865722e-5, isto kao econ.c.
- Sjemena dviju pomoćnih pretraga samo po jednoj vrijednosti (w1max, w3max za 40) nisu zabilježena; služe samo za pragove, ne za konačni skup.
- Recenzija 2. krug (novi recenzent): nema greške koja mijenja broj ili zaključak -> kraj recenzije.
- 12:13 UTC **Drugi ispravak korisnika: ukupno 25 kombinacija.** Plan za 40 arhiviran u final/arhiva_40/. Sve se računa ponovno (nova pretraga, ne podskup od 40). Usporedba: 25 slučajnih na tri listića 10 + 10 + 5.
- Pragovi za 25: zbroj w1 >= 24,555 (najbolje nađeno 24,650; dokazana granica 24,825), zbroj neto >= 12,921 (najbolje 13,052; granica 13,466).
- Pravilo "najviše 2 broja iz zadnjeg kola": 18 krugova slučajnih početaka po varijanti; s pravilom najbolje 0,89608, bez njega 0,89729 -> košta 0,12 postotnih bodova, dakle nije besplatno -> odbačeno za 25.
- Zaustavljanje: ann3 (slučajni početak i dorada), točno kaljenje i puna okolina ne nalaze bolje; puna okolina potvrđuje da nijedna pojedinačna zamjena ne pomaže.
- check.py je namjerno pao dok je izvještaj sadržavao stari popis od 40 kombinacija; nakon novog izvještaja prolazi.
- Recenzija plana za 25: 1. krug našao samo zastarjeli ispis provjere u izvještaju (ispravljeno); 2. krug bez grešaka -> kraj.
- 14:19 UTC **25 kombinacija je odigrano; tražene još 3 s ciljem najvećeg dobitka.** src/plus3.py prolazi sve dopuštene kombinacije (98.333) uz najviše 2 zajednička broja s odigranima; ista trojka je optimum i po P(6+1 >= 50.000) i po neto vrijednosti 7 i 6+1; src/plus3_verify.py to potvrđuje isprobavanjem svih trojki od 7 mogućih kandidata.
- Bez pravila o najviše 2 zajednička broja dobilo bi se 0,21e-6 (0,2 % ukupne šanse za 50.000 EUR), ali bi pala šansa za 5 ili bolje -> pravilo zadržano.
- 15:58 UTC **28 kombinacija je odigrano; tražene još 4 s ciljem vrste 3 (točno 6 pogodaka).** Rok sat vremena. Pretpostavke: isto kolo (103.), svaka na svom listiću.
- Šansa za vrstu 3 jednaka je za svaku kombinaciju (5.292 od 188.286.560) i zbraja se čim je presjek <= 4 -> izbor može mijenjati samo iznos. Presjek <= 2 ostavlja samo slabe kombinacije (najviše 2.318 EUR po glavnom modelu), <= 3 daje 3.516, <= 4 daje 3.831 EUR (točni maksimumi, src/plus4.py).
- Test za šesticu (src/lift6.py): 16 metoda na 556 kola, položaj 196 kombinacija sa 6 pogodaka u poretku metode; najbolji z = +2,48 (izbjegavanje zadnjeg kola), porast u najboljih 1 % 1,04 +- 0,05 -> nema koristi. Prva verzija testa prekoračila je vrijeme (170 s), druga traje 23 s.
- Slaba točka glavnog modela: na 20 najnepopularnijih izdvojenih kola predviđa 43 dobitnika šestice, stvarno 60; donja granica popularnosti oko 0,6-0,7 bolje opisuje podatke (results/plus4/floor_weights.txt). Zato iznos = prosjek 4 modela (glavni; parovi uz 30 % slučajnih; parovi + nizovi; razmaci + desetice + zadnja znamenka) i granica 0 / 0,5 / 0,6 s težinama iz izdvojenih kola.
- Odbačeno: skup s najvećim iznosom po glavnom modelu (14 15 20 21 22 27 28 ...): prednost od 316 EUR pada na 0-13 EUR uz granicu 0,6, a gubi oko 2.000 izvlačenja s 5 ili bolje.
- Izbor: iznos unutar 4 % od najvećeg (2.999 EUR), najmanji gubitak za 5 ili bolje (+72 izvlačenja slobode), 1-2 broja iz zadnjeg kola (besplatno), zatim najveći P(bilo koji dobitak).
- Greška usput: prag je programu pick4 bio predan kao "np.float64(...)" i pročitan kao 0; ispravljeno prije izbora. Potpuna tablica za svaki model (value6) bila je prespora -> direct6.c računa samo kandidate.
- Provjera iznosa: direct6.c i src/exact6_models.py (Python, bez zajedničkog koda) razlikuju se najviše 0,0005 EUR; stvarna kola: results/plus4/real_payouts.txt.
- Recenzija 4 nove kombinacije, 1. krug: listići, šanse i iznosi potvrđeni; greška u opisu (5.403.252 nisu sve kombinacije s najviše 4 zajednička broja, nego one nakon izbacivanja uzoraka; svih je 6.496.740) -> ispravljeno. Recenzentov jednostavni model (samo brojevi) daje 2.730-2.790 EUR prema 2.180 za slučajnu i 21,9-22,7 EUR povrata -> dodano u izvještaj kao opreznija procjena.
