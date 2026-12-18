"""FAZA 2 (ograde i validacija) i FAZA 3 (početni skup)."""
import ej44common as C
import init_set


def test_validation_rules():
    good = [((1, 2, 3, 4, 5), (1, 2)), ((6, 7, 8, 9, 10), (3, 4))]
    assert C.validate_rows(good, n_expected=2) == []
    assert C.validate_rows(good, n_expected=44)                                   # broj redaka
    assert C.validate_rows([((1, 2, 3, 4, 51), (1, 2))])                          # izvan 1-50
    assert C.validate_rows([((1, 1, 3, 4, 5), (1, 2))])                           # ponovljen glavni
    assert C.validate_rows([((1, 2, 3, 4, 5), (1, 13))])                          # Euro izvan 1-12
    assert C.validate_rows([((1, 2, 3, 4, 5), (2, 2))])                           # ponovljen Euro
    assert C.validate_rows(good + [((5, 4, 3, 2, 1), (2, 1))])                    # duplikat retka
    played = [((1, 2, 3, 4, 5), (9, 10))]
    errs = C.validate_rows(good, played)
    assert any("glavni 5-set" in e for e in errs)                                 # isti glavni 5-set kao odigrani
    assert any("jednak odigranom" in e for e in C.validate_rows(good, [((1, 2, 3, 4, 5), (1, 2))]))


def test_parse_played_format(tmp_path):
    p = tmp_path / "played.txt"
    p.write_text("# komentar\n\n1 2 3 4 5 | 6 7\n50 49 48 47 46 | 12 11\n")
    assert C.load_played(str(p)) == [((1, 2, 3, 4, 5), (6, 7)), ((46, 47, 48, 49, 50), (11, 12))]
    e = tmp_path / "empty.txt"
    e.write_text("# prazno\n")
    assert C.load_played(str(e)) == []


def test_dispersion_metrics():
    rows = [((1, 2, 3, 4, 5), (1, 2)), ((1, 2, 6, 7, 8), (1, 2)), ((9, 10, 11, 12, 13), (3, 4))]
    d = C.dispersion(rows)
    assert d["max_main_overlap"] == 2
    assert d["repeated_main_pairs"] == 1 and d["repeated_euro_pairs"] == 1
    assert not C.dispersion_ok(rows)


def test_init_set_constraints():
    for _ in range(5):
        rows = init_set.make_init_set(44)
        assert C.validate_rows(rows, n_expected=44) == []
        assert init_set.check_init_constraints(rows)
        um, ue = C.usage(rows)
        assert sorted(um.values()) == [4] * 30 + [5] * 20
        assert sorted(ue.values()) == [7] * 8 + [8] * 4
        d = C.dispersion(rows)
        assert d["max_main_overlap"] <= 1 and d["repeated_euro_pairs"] == 0
        assert C.dispersion_ok(rows)


def test_init_set_respects_played():
    base = init_set.make_init_set(44)
    played = base[:10]                                   # zabrani točno te glavne 5-setove
    rows = init_set.make_init_set(44, played)
    mains = {m for m, _ in rows}
    assert not mains & {m for m, _ in played}
    assert C.validate_rows(rows, played, 44) == []
