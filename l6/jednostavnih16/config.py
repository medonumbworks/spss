# config.py - 16 jednostavnih kombinacija Loto 6, nista nije uplaceno (izvlacenje nedjelja 20.12.2026)
N = 16                 # broj novih kombinacija (cijeli broj >= 1)
CIJENA = 0.25          # cijena jedne kombinacije u EUR: iz ranijeg zadatka (50 EUR za 200); NIJE provjerena na lutrija.hr
BUDZET_EUR = 4         # nije zadan u zadatku: uzeto 16 x 0,25 = 4 EUR
PRAG_VELIKI = 10000    # prag velikog dobitka u EUR, za P(ukupni dobitak >= PRAG_VELIKI)
BEZ_SUSJEDNIH = True   # ukljuceno jer ovdje ne kosta nista: postize se preimenovanjem brojeva najboljeg skupa
MAX_ZAJEDNICKIH = 5    # "max dobitak": bez ogranicenja (najbolji skup ionako dijeli najvise 1 broj po paru)
