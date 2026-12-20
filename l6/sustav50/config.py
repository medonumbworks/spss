# config.py - ulaz za sustav.py (Loto 6, puni sustavi, izvlacenje nedjelja 20.12.2026)
# Pokretanje:  python3 sustav.py --dir sustav50
N = 50                 # broj punih sustava
K = 7                  # puni sustav od 7 brojeva = 7 kombinacija
CIJENA = 0.25          # cijena jedne kombinacije u EUR - NIJE PROVJERENA na uplatnom mjestu
BUDZET_EUR = 87.5      # nije zadan: uzet je ulog 50 x 7 x 0,25
JOKER_N = 10           # broj Joker brojeva
CIJENA_JOKER = None    # nepoznata (nije provjerena): ulog za Joker nije u provjeri budzeta
PRAG_VELIKI = 10000    # prag velikog dobitka u EUR (samo uz iznose u prizes.csv)
BEZ_SUSJEDNIH = False  # "max dobitak": pravilo ne podize nijednu vjerojatnost
MAX_ZAJEDNICKIH = 5    # 5 = ne ogranicava (dva sustava ionako ne smiju dijeliti kombinaciju)
