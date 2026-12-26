#!/usr/bin/env python3
"""Writes IZVJESTAJ.md and final/PLAN.md; every number of the 25-ticket plan comes from final/draws.json, final/check.txt, final/meta.json and closed forms. usage: report.py [review text]"""
import json, sys, re
N=6724520; D=json.load(open('final/draws.json')); M=json.load(open('final/meta.json')); T=[list(map(int,l.split()))[1:] for l in open('final/plan.txt') if l.strip()]; n=len(T); q=1-521180/N; NL=40437; W=7/60
hr=lambda x,d: f"{x:,.{d}f}".replace(",","_").replace(".",",").replace("_","."); f=lambda k:1-(1-k/N)**n; odd=lambda p: hr(round(1/p,-1) if 1/p<100000 else round(1/p),0)
net=lambda g:g-(.1*max(0,min(g,1500)-100)+.15*max(0,min(g,4000)-1500)+.2*max(0,min(g,70000)-4000)+.3*max(0,g-70000))
R=D[0]['res']; L=n*q; LR=2*q**10+q**5; dsr=LR/(NL+LR)*W; p50r=9.08674e-7*n; P1r=n/N+p50r+dsr; netr=.452218*n; dsnr=LR/(NL+LR)*9820; P1=R['P1_ge50k']; tot=R['net_tiers']+R['ds_net']; totr=netr+dsnr
w={}
for x in D[:7]:
    a=w.setdefault(x['draw'],[0,0,x['S'],x['P61']]); a[0]+=x['weight']*x['res']['P1_ge50k']; a[1]+=x['weight']*(x['res']['net_tiers']+x['res']['ds_net'])
t,d30,d2,d6=[w[k] for k in("2026-12-26","2026-12-30","2027-01-02","2027-01-06")]; C=D[7]; big=R['net']['7']+R['p50_61']*net(89556)+R['p_ds100k']*net(1e5); bigc=C['res']['net']['7']+C['res']['net']['6+1']+C['res']['p_ds100k']*net(1e5)
ds=lambda nl: L/(nl+L)*W+n/N+R['p50_61']; ub=n/N+M['b1']*1e-6+R['p_ds100k']; nods=n/N+R['p50_61']; any_=R['p_any']; ge5=n*8135/N; ge6=n*197/N; pc=lambda p,d: hr(100*p,d)+" %"
chk=open('final/check.txt').read().strip(); rev=sys.argv[1] if len(sys.argv)>1 else "u tijeku"
lines=[f"{i+1:2d}.  "+"  ".join(f"{x:2d}" for x in s) for i,s in enumerate(T)]
rep=f"""# Loto 7: plan za {n} kombinacija

Stanje: subota 26. 12. 2026. Oznake: **[D]** dokazano, **[I]** izračunato, **[P]** procijenjeno, **[PP]** pretpostavljeno.

**Ukratko:** igraj večeras (103. kolo) i svaku od {n} kombinacija uplati na **zaseban listić**. Šansa za barem 50.000 EUR tada je oko 1 : {odd(P1)}, a s {n} slučajnih kombinacija na tri listića oko 1 : {odd(P1r)}, dakle oko {hr(P1/P1r,1)} puta veća [P]. Gotovo sva razlika dolazi od broja listića (Druga šansa), a ne od izbora brojeva. Očekivani je rezultat i dalje gubitak: od uloženih {n} EUR vraća se prosječno oko {hr(tot,1)} EUR.

## 1. Kombinacije i listići

```
{chr(10).join(lines)}
```

- Uplati **{n} listića, svaki s jednom kombinacijom i samo za jedno kolo** (1 EUR po listiću, ukupno {n} EUR). Na papirnatom listiću ispuni samo jedno polje. Bez sistema i bez pretplate.
- Provjeri da na svakoj potvrdi piše jedna kombinacija, 103. kolo i 26. 12. 2026. Nemoj dopustiti da ti prodajno mjesto spoji kombinacije na jednu potvrdu.
- Joker nije u planu. Zasebna je igra uz doplatu, a po euru daje manju šansu za 100.000 EUR nego još jedan zaseban listić [P].
- **Čuvaj svih {n} potvrda.** Nedobitne sudjeluju u Drugoj šansi, pa uz brojeve provjeri i izvučeni uplatni broj. Javiti se treba u roku od 20 dana. Biraj okretanje kola, a ne 150 EUR.

## 2. Usporedba za večerašnje kolo

| | Ovaj plan | {n} slučajnih na 3 listića (10 + 10 + 5) |
|---|---|---|
| **Barem 50.000 EUR (bruto)** [P] | **{pc(P1,5)} (1 : {odd(P1)})** | {pc(P1r,5)} (1 : {odd(P1r)}) |
| – od toga Druga šansa, 100.000 EUR [P] | {pc(R['p_ds100k'],5)} | {pc(dsr,5)} |
| – od toga 6+1 s isplatom od barem 50.000 EUR [P] | {pc(R['p50_61'],5)} | {pc(p50r,5)} |
| Sedmica [I] | {pc(n/N,6)} (1 : {hr(N/n,0)}) | {pc(f(1),6)} |
| 6+1 [I] | {pc(7*n/N,6)} (1 : {hr(N/n/7,0)}) | {pc(f(7),6)} |
| 6 ili bolje [I] | {pc(ge6,5)} | {pc(f(197),5)} |
| 5 ili bolje [I] | {pc(ge5,4)} | {pc(f(8135),4)} |
| Bilo koji dobitak [I] | {pc(any_,3)} | {pc(f(521180),3)} |
| Očekivani neto povrat na {n} EUR [P] | **{hr(tot,2)} EUR** ({hr(R['net_tiers'],2)} iz igre + {hr(R['ds_net'],2)} iz Druge šanse) | {hr(totr,2)} EUR ({hr(netr,2)} + {hr(dsnr,2)}) |

Neto nakon poreza po razredima: 1.000.000 → {hr(net(1e6),0)} EUR; 100.000 → {hr(net(1e5),0)} EUR; večerašnji fond 6+1 od 89.556 → {hr(net(89556),0)} EUR. Kada bilo što dobiješ, igra prosječno isplati {hr(R['net_tiers']/any_,2)} EUR neto prema {hr(netr/f(521180),2)} EUR kod slučajnih. Većina tih dobitaka iznosi samo nekoliko eura.

## 3. Koje kolo igrati

| Kolo | Prodaja [P] | Fond 6+1 | P(≥ 50.000 EUR) [P] | Očekivani neto [P] |
|---|---|---|---|---|
| **sub 26. 12.** | {hr(t[2],0)} | 89.556 | **{pc(t[0],5)}** | {hr(t[1],2)} EUR |
| sri 30. 12. | {hr(d30[2],0)} | 97.628 ako ga nitko ne osvoji | {pc(d30[0],5)} | {hr(d30[1],2)} EUR |
| sub 2. 1. | {hr(d2[2],0)} | 104.511 ako ga nitko ne osvoji | {pc(d2[0],5)} | {hr(d2[1],2)} EUR |
| **sri 6. 1.** | {hr(d6[2],0)} | 110.364 ako ga nitko ne osvoji (P = 0,62) | **{pc(d6[0],5)}** | {hr(d6[1],2)} EUR |

- **Večeras i 6. siječnja praktički su jednaki.** 6. siječnja vodi za {hr(100*(d6[0]/t[0]-1),1)} % po točkastoj procjeni, ali se omjer prodaje u ta dva kola može prognozirati samo na oko ±6 %, a očekivani je neto povrat gotovo isti. Biram večeras jer je stanje fondova već poznato.
- Uplata je do 18:30, izvlačenje u 20:00. **Ako ne stigneš, igraj 6. siječnja**, a preskoči 30. 12. Praznikom je prodaja manja, pa je i manje listića u Drugoj šansi.
- Jackpot je večeras zajamčenih 1.000.000 EUR. Njegova visina ne mijenja šansu za 50.000 EUR, pa ga po tvojim kriterijima ne vrijedi čekati.
- **Drugačija definicija, „najveći iznos“:** kad jackpot dosegne granicu od 2.000.000 EUR, višak ide u 6+1. Uz fond 6+1 od 300.000 EUR [PP] dobici od barem 50.000 EUR vrijede očekivano {hr(bigc,1)} EUR neto na {n} EUR, prema {hr(big,1)} EUR večeras, ali je šansa za takav dobitak manja ({pc(C['res']['P1_ge50k'],4)}). To se očekuje tek oko rujna 2027., i to s vjerojatnošću oko 19 % [P].

## 4. Što je koji pristup donio

| Pristup | Učinak |
|---|---|
| Druga šansa, {n} zasebnih listića | **Najveći učinak:** {hr(L/LR,1)} puta više očekivanih nedobitnih listića ({hr(L,2)} prema {hr(LR,2)}). Više od {n} listića za {n} EUR nije moguće [D] |
| Kombinatorni dizajn (najviše 2 zajednička broja u paru) | Dostiže dokazane maksimume za 5 ili bolje i 6 ili bolje [D]; +{hr(100*(ge5-f(8135)),3)} postotnih bodova za 5 ili bolje |
| Popularnost brojeva (model na 300 kola, provjeren na izdvojenim kolima) | +{hr(100*(R['p50_61']/p50r-1),1)} % šanse da 6+1 isplati barem 50.000 EUR i +{hr(R['net_tiers']-netr,2)} EUR neto. Igrači izbjegavaju susjedne brojeve te 14, 15, 20, 21, 22 i 1, a vole 7, 9, 5, 3 i 11 |
| Kaljenje sa zamjenskom mjerom (parovi i trojke) | Najbolja metoda: +{hr(100*(any_-f(521180)),1)} postotnih bodova za bilo koji dobitak |
| Točno kaljenje i pretraga pune okoline | {M['methods']} |
| Linearno programiranje | Samo gornje granice (dolje) |
| Cjelobrojno programiranje, simetrični skupovi | Bez koristi: prvo nije našlo dopušten skup u 10 minuta, drugi imaju slabiju neto vrijednost (oboje ispitano na 30 kombinacija) |
| Izbor kola | Večeras +{hr(100*(t[0]/d30[0]-1),0)} % prema 30. 12. |
| Fizička pristranost kuglica | Bez koristi: 856 kola prolazi sve standardne testove |
| Vrući, hladni, zakašnjeli brojevi, Markov, strojno učenje | Bez koristi: na 556 kola ništa nije bolje od slučaja (najbolji z = +1,09) |
| Manje ponavljanja iz prošlog kola (68 od 855, očekivano 107) | Nije potvrđeno na drugim igrama. {M['tie']} |

## 5. Provjere, granice i što potvrditi

**Dvostruko brojenje.** C prolazi kroz svih 188.286.560 ishoda, a Python broji drugom metodom bez zajedničkog koda. Ispis `check.py`:

```
{chk}
```

**Ostale provjere**
- Mala lutrija s isprobanim svim skupovima: glavni optimizator našao je optimum u 3 od 3 slučaja.
- Novac: C {hr(R['net_tiers'],2)} EUR, neovisna simulacija {M['mc']} EUR. Kanal 6+1 točno izračunat dvaput: C {hr(R['p50_61']*1e5,5)} × 10⁻⁵, Python {hr(M['p61py']*1e5,5)} × 10⁻⁵.
- Neovisni recenzent: {rev}

**Koliko je plan blizu optimuma**
- Za 5 ili bolje, 6 ili bolje i broj listića: optimalno [D].
- Šansa za 50.000 EUR: uz isti model najviše {hr(100*(1-P1/ub),2)} % ispod dokazane gornje granice. Neto iz igre: {hr(100*(1-M['w3']/M['b3']),1)} % ispod granice.
- Bilo koji dobitak: **nije dokazano optimalno.** Stao sam jer tri metode više nisu našle bolje.
- Jednakima sam smatrao skupove unutar 0,1 % po prvom i 1 % po trećem kriteriju, pa među njima birao najveću šansu za bilo koji dobitak.

**Što je nesigurno**
- Stranica lutrija.hr blokira automatski pristup, pa pravila Druge šanse znam samo iz posrednih izvora. Procjena je 40.437 tuđih nedobitnih listića; raspon 30.800–53.100 daje šansu od {pc(ds(30800),5)} do {pc(ds(53100),5)}. Jedan recenzent drži da je raspon preuzak prema dolje: uz 13.000 listića šansa bi bila oko {pc(ds(13000),4)}.
- Ako Druga šansa ne vrijedi tako, plan ima {pc(nods,5)} prema {pc(n/N+p50r,5)}. Preporuka ostaje ista jer {n} listića košta jednako.
- Fond 6+1 od 89.556 EUR izračunat je iz pravila koje pogađa 14 ranijih isplata (najveća razlika 1,59 EUR), a nije službena objava.

**Prije uplate potvrdi kod Hrvatske lutrije**
1. Izvlači li Druga šansa jedan nedobitni **listić** po uplatnom broju i vrijedi li za listić s jednom kombinacijom?
2. Nosi li i dalje 7 od 60 polja na kolu 100.000 EUR?
3. Koji je večerašnji fond 6+1 i do kada se prima uplata na blagdan?

**Pretpostavke:** usporedba je {n} slučajnih kombinacija na tri listića (10 + 10 + 5); ostala polja kola nose po 1.000 EUR; treći kriterij mjerim ukupnim očekivanim neto iznosom. Sjemena završne pretrage su kriptografska, pa nitko tko ponovi postupak neće dobiti isti skup.

**Glavni izvori:** [LotteryExtreme, rezultati i isplate](https://www.lotteryextreme.com/croatia/loto7-results) · [Narodne novine 72/2025](https://narodne-novine.nn.hr/clanci/sluzbeni/2025_04_72_937.html) · [Zakon o igrama na sreću](https://www.zakon.hr/z/315/zakon-o-igrama-na-srecu) · [pravilo Druge šanse, casino.hr](https://casino.hr/hrvatska-lutrija-loto-igre/) (samo preko tražilice) · [kolo sa 7 polja od 100.000 EUR, KAportal](https://kaportal.net.hr/aktualno/vijesti/1381677/) (samo preko tražilice) · [rok uplate, geek.hr](https://geek.hr/jackpot/clanak/kada-su-loto-izvlacenja/) (samo preko tražilice). Svi izvori: `sources/sources.md`. Raniji plan za 40 kombinacija: `final/arhiva_40/`.
"""
open('IZVJESTAJ.md','w').write(rep)
en=lambda s:s.replace('faza 2 mil.','2M cap phase').replace('neosvojen','not won before').replace('osvojen prije','won before').replace('pretpostavka','assumed')
open('final/PLAN.md','w').write(f"""# Final plan ({n} combinations, {n} EUR; comparison = {n} random combinations on three slips 10+10+5)
Tickets: final/plan.txt ("slip n1..n7"), {n} slips with ONE combination each, all in ONE draw.
Draw: Sat 26 Dec 2026 and Wed 6 Jan 2027 are treated as EQUAL: 6 Jan leads by {100*(d6[0]/t[0]-1):.1f} % on the point estimate of P(>=50,000), the ratio of the two sales forecasts is uncertain by about 6 % (4.1 % per draw), expected net {t[1]:.2f} and {d6[1]:.2f} EUR. Between equal draws the plan takes 26 Dec (103rd round, pay before 18:30 local), because the state of the pools is known today; if missed, 6 Jan. Avoid 30 Dec.

## Claims for 26 Dec 2026
| quantity | plan | {n} random on 3 slips |
|---|---|---|
| P(>= 50,000 EUR) | {P1:.4e} | {P1r:.4e} |
| of which second chance ("Druga sansa") 100,000 EUR | {R['p_ds100k']:.4e} | {dsr:.4e} |
| P(7) | {n/N:.5e} | {f(1):.5e} |
| P(6+1) | {7*n/N:.5e} | {f(7):.5e} |
| P(6+1 and the prize is >= 50,000) | {R['p50_61']:.4e} | {p50r:.4e} |
| P(6 or better) | {100*ge6:.6f} % | {100*f(197):.6f} % |
| P(5 or better) | {100*ge5:.6f} % | {100*f(8135):.6f} % |
| P(any prize) | {100*any_:.6f} % | {100*f(521180):.5f} % |
| expected losing slips | {L:.4f} | {LR:.4f} |
| expected net from tiers (EUR) | {R['net_tiers']:.2f} | {netr:.2f} |
| expected net from second chance (EUR) | {R['ds_net']:.2f} | {dsnr:.2f} |

## Inputs and assumptions
- Sales 131,823 combinations (forecast for a public holiday, 90 % range 122,667-141,662); 1 % of the fund u = 594.5 EUR; tier pools 13u (6), 3u (5+1), 10u (5), 3u (4+1), 14u (4), 7u (3+1); 0+1 fixed 1 EUR; an empty tier 6 falls to 5+1.
- Jackpot 1,000,000 EUR guaranteed; 6+1 pool for 26 Dec = carry 83,610.95 + 10u = 89,556 EUR (minimum 50,000).
- Second chance: one losing slip of all is drawn by its slip number; wheel with 60 fields, 7 pay 100,000 EUR. Other players' losing slips estimated at 40,437 (90 % range about 30,800-53,100). Net value of being drawn 9,820 EUR (other fields taken as 1,000 EUR gross).
- Tax per prize, in bands: 10 % above 100, 15 % above 1,500, 20 % above 4,000, 30 % above 70,000 EUR.
- Other players' choices: popularity model fitted on 300 draws (data/winners.csv); the plan's tickets are less popular than average.

## Draws for the same tickets (weight = probability of the state of the 6+1 pool)
| draw | state | weight | sales | 6+1 pool | losing slips | P(>=50,000) | net tiers | net second chance |
|---|---|---|---|---|---|---|---|---|
"""+"\n".join(f"| {en(x['draw'])} | {en(x['note'])} | {x['weight']:.3f} | {x['S']} | {x['P61']} | {x['NL']} | {x['res']['P1_ge50k']:.4e} | {x['res']['net_tiers']:.2f} | {x['res']['ds_net']:.2f} |" for x in D)+"\n\nWeighted over both states: "+"; ".join(f"{d}: P(>=50,000) {a[0]:.4e}, net {a[1]:.2f} EUR" for d,a in w.items())+".\n")
print("written", P1, P1r, tot, totr)
