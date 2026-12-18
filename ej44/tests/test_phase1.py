"""FAZA 1 — testovi točnog evaluatora. Moraju proći prije nastavka."""
import math
import random
from fractions import Fraction

import pytest

import ej44common as C
from numpy_reference import reference_eval

T = C.TOTAL_DRAWS


def test_parameters():
    assert C.MAIN_DRAWS == 2_118_760
    assert C.EURO_PAIRS == 66
    assert T == 139_838_160


def test_hypergeometric_single_line_formulas():
    # glavni C(5,m)·C(45,5−m)/C(50,5); Euro 45/66, 20/66, 1/66
    assert [C.p_euro(e) for e in range(3)] == [Fraction(45, 66), Fraction(20, 66), Fraction(1, 66)]
    assert sum(C.p_main(m) for m in range(6)) == 1
    assert C.p_main(4) + C.p_main(5) == Fraction(226, 2_118_760)
    assert C.p_main(3) + C.p_main(4) + C.p_main(5) == Fraction(10_126, 2_118_760)
    p_any = C.p_single_any()
    assert p_any == Fraction(4_393_191, T)
    assert round(float(p_any) * 100, 4) == 3.1416          # 3,1416 %
    assert round(1 / float(p_any), 2) == 31.83              # oko 1 : 31,83
    assert round(float(C.p_main(4) + C.p_main(5)) * 100, 5) == 0.01067
    assert round(float(C.p_main(3) + C.p_main(4) + C.p_main(5)) * 100, 4) == 0.4779
    assert C.p_single_hi() == Fraction(24_816, T)
    assert round(float(C.p_single_hi()) * 100, 5) == 0.01775
    assert C.p_class("I") == Fraction(1, T)


def _single(row):
    return C.run_evaluator([row])


@pytest.mark.parametrize("row", [((1, 2, 3, 4, 5), (1, 2)), ((7, 19, 23, 38, 50), (5, 12)),
                                 ((32, 33, 41, 44, 49), (3, 9))])
def test_evaluator_single_line(row):
    r = _single(row)
    assert r["cells_pass2"] == T
    assert r["any_pass1"] == r["any_pass2"] == 4_393_191          # 3,1416 %
    assert r["main_draws_max_hits_ge"][3] == 226                  # P(glavni>=4) = 226/2.118.760
    assert r["main_draws_max_hits_ge"][2] == 10_126               # P(glavni>=3) = 10.126/2.118.760
    assert r["hi_I_VII"] == 24_816                                # P(I–VII) ≈ 0,01775 %
    assert r["jackpot_I"] == 1                                    # P(I) = 1/139.838.160
    assert r["class_presence"] == [C.cells_single(c) for c in C.CLASSES]


def _random_rows(n, rng):
    rows = set()
    while len(rows) < n:
        rows.add((tuple(sorted(rng.sample(range(1, 51), 5))), tuple(sorted(rng.sample(range(1, 13), 2)))))
    return sorted(rows)


def test_ev_invariance_any_distinct_set():
    """Činjenica 3: očekivani povrat ne ovisi o metodi — zbroj dobitaka = n × (iznos jednog retka)."""
    prizes = C.prizes_cents(C.load_prizes())
    one = sum(C.cells_single(c) * p for c, p in zip(C.CLASSES, prizes))
    rng = random.Random(7)
    for n in (2, 44):
        r = C.run_evaluator(_random_rows(n, rng))
        assert r["prize_sum_cents"] == n * one
        assert r["class_line_hits"] == [n * C.cells_single(c) for c in C.CLASSES]


def test_jackpot_exact_for_44_distinct():
    """Činjenica 2: P(I) = 44/139.838.160 = 1 : 3.178.140 za 44 različita retka."""
    r = C.run_evaluator(_random_rows(44, random.Random(11)))
    assert r["jackpot_I"] == 44
    assert Fraction(44, T) == Fraction(1, 3_178_140)


def _cluster_rows():
    # namjerno gusti skup (preklapanja, ponovljeni Euro parovi) da se testiraju kombinacije dobitaka
    core = [3, 8, 15, 22]
    rows = []
    others = [x for x in range(1, 51) if x not in core]
    for k in range(10):
        rows.append((tuple(sorted(core + [others[k]])), (1, 2) if k % 2 else (1, 3)))
    rng = random.Random(5)
    while len(rows) < 44:
        r = (tuple(sorted(rng.sample(range(1, 51), 5))), tuple(sorted(rng.sample(range(1, 7), 2))))
        if r not in rows:
            rows.append(r)
    return rows


@pytest.mark.parametrize("which", ["random44", "cluster44"])
def test_evaluator_matches_numpy_reference(which):
    prizes = C.prizes_cents(C.load_prizes())
    thr = C.eur_to_cents(C.load_config()["ulog"])
    rows = _random_rows(44, random.Random(3)) if which == "random44" else _cluster_rows()
    r = C.run_evaluator(rows, prizes, thr)
    ref = reference_eval(rows, prizes, thr)
    assert r["any_pass1"] == r["any_pass2"] == ref["any"]
    assert r["hi_I_VII"] == ref["hi"]
    assert r["iv_or_better"] == ref["iv"]
    assert r["jackpot_I"] == ref["jackpot"]
    assert r["ret"] == ref["ret"]
    assert r["class_presence"] == ref["presence"]
