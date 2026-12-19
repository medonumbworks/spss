# config.py - dodatnih 300 kombinacija Loto 6 uz 200 iz l6/kombinacije.xlsx (izvlacenje nedjelja 20.12.2026)
N = 300                # broj novih kombinacija (cijeli broj >= 1)
CIJENA = 0.25          # cijena jedne kombinacije u EUR: iz zadatka (50 EUR za 200); NIJE provjerena na lutrija.hr
BUDZET_EUR = 75        # nije zadan u zadatku: uzeto 300 x 0,25 = 75 EUR (ukupno s prvih 200: 125 EUR)
PRAG_VELIKI = 10000    # prag velikog dobitka u EUR, za P(ukupni dobitak >= PRAG_VELIKI)
BEZ_SUSJEDNIH = False  # "max dobitak": pravilo iskljuceno (kod 200 je kostalo 0,0999 pp na P(4+))
MAX_ZAJEDNICKIH = 5    # "max dobitak": bez ogranicenja (5 = samo bez duplikata, i prema played.txt)
