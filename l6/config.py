# config.py - ulaz za l6.py (Loto 6, izvlacenje nedjelja 20.12.2026)
N = 200                # broj novih kombinacija (cijeli broj >= 1)
CIJENA = 0.25          # cijena jedne kombinacije u EUR: iz zadatka (50 EUR za 200 kombinacija);
                       # sluzbena cijena NIJE provjerena (lutrija.hr nije bila dostupna) - provjerite
                       # na uplatnom mjestu; ako je veca, 200 x CIJENA > 50 i program se zaustavlja
BUDZET_EUR = 50        # najvise EUR za nove kombinacije; mora vrijediti N * CIJENA <= BUDZET_EUR
PRAG_VELIKI = 10000    # prag velikog dobitka u EUR, za P(ukupni dobitak >= PRAG_VELIKI)
BEZ_SUSJEDNIH = True   # nijedna nova kombinacija nema dva uzastopna broja (npr. 14 i 15)
MAX_ZAJEDNICKIH = 3    # najvise zajednickih brojeva izmedu dviju kombinacija (novih i iz played.txt)
