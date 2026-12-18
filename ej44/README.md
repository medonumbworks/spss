# ej44 – 44 retka Eurojackpota (5 od 50 + 2 od 12)

Sve vjerojatnosti računaju se egzaktno prebrojavanjem svih 139.838.160 izvlačenja.

| datoteka | uloga |
|---|---|
| `config.py`, `prizes.csv`, `played.txt` | ulaz (predlošci se sami stvore ako ne postoje) |
| `evaluator.c` | FAZA 1: egzaktni evaluator (bitmaske, OpenMP) |
| `ej44common.py` | hipergeometrijske formule, učitavanje, ograde (FAZA 2), raspršenost |
| `init_set.py` | FAZA 3: početni skup (`secrets`), korištenje 4/5 i 7/8, pakiranje, različiti Euro parovi |
| `anneal.c` | FAZA 4: simulirano kaljenje s inkrementalnim brojačima (+ samoprovjera) |
| `run_all.py` | FAZA 4–5: ≥20 pokretanja po varijanti A/B/C/D, egzaktni izbor, tie-break, usporedbe |
| `report.py` | FAZA 6: `report.md` i `best_set.xlsx` |
| `tests/` | testovi (pytest) |

Pokretanje:

```
make                      # evaluator, anneal
python3 -m pytest -q tests
python3 run_all.py        # rezultati u results/summary.json, skupovi u sets/
python3 report.py         # report.md, best_set.xlsx
```
