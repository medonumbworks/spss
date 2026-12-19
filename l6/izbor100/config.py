# config.py - izbor 100 od dodatnih 300 (dodatnih300/kombinacije.xlsx) uz 200 vec uplacenih (izvlacenje nedjelja 20.12.2026)
N = 100                # broj kombinacija koje se izdvajaju iz kandidata
CIJENA = 0.25          # cijena jedne kombinacije u EUR: iz zadatka (50 EUR za 200); NIJE provjerena na lutrija.hr
BUDZET_EUR = 25        # nije zadan: uzeto 100 x 0,25 = 25 EUR (ukupno s uplacenih 200: 75 EUR)
PRAG_VELIKI = 10000    # prag velikog dobitka u EUR (ovdje se ne koristi)
BEZ_SUSJEDNIH = False  # kao kod dodatnih 300 ("max dobitak"): bez pravila
MAX_ZAJEDNICKIH = 5    # bez ogranicenja (5 = samo bez duplikata, i prema played.txt)
