# config.py - ulaz za l7.py (Loto 7, izvlacenje subota 19.12.2026)
# Upisite N i BUDZET_EUR, spremite i ponovno pokrenite:  python3 l7.py
N = 122                # broj novih kombinacija (cijeli broj >= 1)
CIJENA = 1.0           # cijena jedne kombinacije u EUR
BUDZET_EUR = 122       # najvise EUR za nove kombinacije; mora vrijediti N * CIJENA <= BUDZET_EUR
PRAG_VELIKI = 10000    # prag velikog dobitka u EUR, za P(ukupni dobitak >= PRAG_VELIKI)
BEZ_SUSJEDNIH = False  # nijedna nova kombinacija nema dva uzastopna broja (npr. 14 i 15)
MAX_ZAJEDNICKIH = 6    # najvise zajednickih brojeva izmedu dviju kombinacija (novih i iz played.txt)
