"""FAZA 4: inkrementalni brojači u anneal.c moraju se slagati s egzaktnim evaluatorom."""
import json
import os
import subprocess

import ej44common as C
import init_set

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNEAL = os.path.join(HERE, "anneal")


def _run(tmp_path, lines):
    jf = tmp_path / "jobs.txt"
    jf.write_text("\n".join(lines) + "\n")
    out = subprocess.run([ANNEAL, "--jobs", str(jf), "--threads", "2"], check=True,
                         capture_output=True, text=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.startswith("{")]


def test_anneal_eval_matches_evaluator(tmp_path):
    p = tmp_path / "init.txt"
    rows = init_set.make_init_set(44)
    C.write_rows(str(p), rows)
    res = _run(tmp_path, [f"mode=eval init={p} seed=1 balanced=1 wa=1 wr=1 wh=1"])[0]
    ev = C.run_evaluator(str(p))
    assert res["wins"] == ev["any_pass1"]
    assert res["hi"] == ev["hi_I_VII"]
    assert res["ret"] == ev["ret"]


def test_anneal_selftest_incremental(tmp_path):
    p = tmp_path / "init.txt"
    C.write_rows(str(p), init_set.make_init_set(44))
    res = _run(tmp_path, [
        f"mode=selftest init={p} seed=7 balanced=1 M=2000 moves=300 checkevery=25 wa=1 wr=1 wh=1",
        f"mode=selftest init={p} seed=8 balanced=1 M=2000 moves=300 checkevery=25 wa=1 wr=0 wh=1",
    ])
    assert len(res) == 2
    for r in res:
        assert r["ok"], r
