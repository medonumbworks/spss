#!/usr/bin/env python3
"""
arv_tasker.py - self-blinding ARV / precognitive free-response trial manager.

Key idea: the target-to-outcome mapping is created only AFTER the session is locked
and the judging is locked. Nobody, including you, can leak a mapping that does not
exist yet. The event (market move, sports result, or a future crypto-random draw)
still resolves later, so the protocol stays precognitive.

Every step appends a record to an append-only ledger (JSONL) whose entries are
hash-chained (each entry stores the SHA-256 of the previous one). Commit the ledger to
git (or upload its hash to OSF) after each step to get third-party timestamps.

Workflow per trial
  1. new-trial      : creates trial id + random coordinate (TRN); you get only the TRN
  2. lock-session   : hashes your session files (scan, transcript) -> locked
  3. draw           : crypto-random candidate set from the pool, shown as A/B/C/D
  4. judge          : you (blind) or a script record ranks of A/B/C/D -> locked
                      (pass rule applied here, pre-registered margin)
  5. assign         : crypto-random mapping outcome -> candidate; prediction issued
                      (rng protocol: skipped, the target is drawn at resolve time)
  6. resolve        : enter the actual outcome (or draw it for rng) -> hit/miss; shows
                      the single feedback image
  7. export         : trials.csv in the schema arv_analysis.py reads
  verify            : checks the hash chain and the order of steps

Usage
  python arv_tasker.py init-pool images/ --pool pool.json
  python arv_tasker.py new-trial --protocol rng_precog --k 4 --conditions cond_meditation=1
  python arv_tasker.py lock-session T0001 session_scan.jpg notes.txt
  python arv_tasker.py draw T0001
  python arv_tasker.py judge T0001 --ranks B=1,D=2,A=3,C=4
  python arv_tasker.py assign T0001          # arv_* protocols only
  python arv_tasker.py resolve T0001 [--outcome up]
  python arv_tasker.py export --out trials.csv
  python arv_tasker.py verify
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import secrets
import sys

LEDGER = "arv_ledger.jsonl"
ORDER = ["tasked", "session_locked", "candidates_drawn", "judged", "assigned", "resolved"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ledger(path: str):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def append(path: str, rec: dict) -> dict:
    entries = read_ledger(path)
    rec = dict(rec, utc=now(), prev_hash=entries[-1]["hash"] if entries else "0" * 64)
    body = json.dumps(rec, sort_keys=True, ensure_ascii=False)
    rec["hash"] = hashlib.sha256(body.encode()).hexdigest()
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
    return rec


def trial_state(entries, tid: str) -> dict:
    st = {"steps": []}
    for e in entries:
        if e.get("trial_id") == tid:
            st["steps"].append(e["step"])
            st.update({k: v for k, v in e.items() if k not in ("hash", "prev_hash", "utc", "step")})
            st[f"{e['step']}_utc"] = e["utc"]
    return st


def require(st: dict, step: str) -> None:
    need = ORDER[ORDER.index(step) - 1]
    if need not in st["steps"]:
        sys.exit(f"error: step '{need}' must come before '{step}'")
    if step in st["steps"]:
        sys.exit(f"error: step '{step}' already done for this trial (no re-dos)")


def cmd_init_pool(a):
    files = sorted(os.path.join(a.dir, f) for f in os.listdir(a.dir)
                   if os.path.splitext(f)[1].lower() in IMG_EXT)
    pool = [{"target_id": f"P{i + 1:04d}", "file": f, "sha256": sha256_file(f),
             "category": os.path.basename(f).split("_")[0]} for i, f in enumerate(files)]
    with open(a.pool, "w", encoding="utf-8") as fh:
        json.dump(pool, fh, indent=1)
    print(f"{len(pool)} targets -> {a.pool}. Name files '<category>_xxx.jpg' so the draw "
          "can keep candidates in different categories (e.g. water_, building_, animal_).")


def cmd_new_trial(a):
    entries = read_ledger(a.ledger)
    n = 1 + len({e["trial_id"] for e in entries if "trial_id" in e})
    tid = f"T{n:04d}"
    trn = f"{secrets.randbelow(10000):04d}-{secrets.randbelow(10000):04d}"
    outcomes = a.outcomes.split(",") if a.outcomes else []
    if a.protocol != "rng_precog" and len(outcomes) != a.k:
        sys.exit("error: arv protocols need exactly k outcomes, e.g. --outcomes up,down")
    conds = dict(kv.split("=") for kv in a.conditions.split(",")) if a.conditions else {}
    append(a.ledger, {"step": "tasked", "trial_id": tid, "trn": trn, "protocol": a.protocol,
                      "k": a.k, "outcomes": outcomes, "event": a.event, "viewer_id": a.viewer,
                      "conditions": conds, "pass_margin": a.pass_margin})
    print(f"trial {tid}: your coordinate is {trn}. Do the session, then lock it.")


def cmd_lock(a):
    entries = read_ledger(a.ledger)
    st = trial_state(entries, a.trial)
    require(st, "session_locked")
    hashes = {os.path.basename(f): sha256_file(f) for f in a.files}
    append(a.ledger, {"step": "session_locked", "trial_id": a.trial, "session_files": hashes,
                      "confidence": a.confidence})
    print(f"locked {len(hashes)} file(s). Commit {a.ledger} now (git commit / OSF).")


def cmd_draw(a):
    entries = read_ledger(a.ledger)
    st = trial_state(entries, a.trial)
    require(st, "candidates_drawn")
    with open(a.pool, encoding="utf-8") as fh:
        pool = json.load(fh)
    recent = set()
    for e in entries[::-1]:
        if e["step"] == "candidates_drawn":
            recent.update(c["target_id"] for c in e["candidates"].values())
            if len(recent) >= a.no_reuse * st["k"]:
                break
    rng = secrets.SystemRandom()
    avail = [p for p in pool if p["target_id"] not in recent]
    rng.shuffle(avail)
    chosen, cats = [], set()
    for p in avail:  # different categories first, for maximal distinctness
        if p["category"] not in cats:
            chosen.append(p)
            cats.add(p["category"])
        if len(chosen) == st["k"]:
            break
    if len(chosen) < st["k"]:
        sys.exit("error: pool too small / not enough distinct categories")
    labels = "ABCDEFGH"[: st["k"]]
    cands = {lab: {"target_id": p["target_id"], "file": p["file"], "sha256": p["sha256"]}
             for lab, p in zip(labels, chosen)}
    append(a.ledger, {"step": "candidates_drawn", "trial_id": a.trial, "candidates": cands})
    print("Judge these WITHOUT knowing any outcome link (none exists yet):")
    for lab, c in cands.items():
        print(f"  {lab}: {c['file']}")


def cmd_judge(a):
    entries = read_ledger(a.ledger)
    st = trial_state(entries, a.trial)
    require(st, "judged")
    ranks = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.ranks.split(",")}
    if sorted(ranks) != sorted(st["candidates"]) or sorted(ranks.values()) != list(range(1, st["k"] + 1)):
        sys.exit("error: give every label exactly one rank 1..k")
    scores = json.loads(a.scores) if a.scores else {}
    top = min(ranks, key=ranks.get)
    passed = 0
    if scores and st.get("pass_margin"):
        s = sorted(scores.values(), reverse=True)
        passed = int(len(s) > 1 and s[0] - s[1] < st["pass_margin"])
    append(a.ledger, {"step": "judged", "trial_id": a.trial, "ranks": ranks, "scores": scores,
                      "judge_top_label": top, "judge_method": a.method, "pass": passed})
    print(f"judging locked; top = {top}{' (PASS: margin below pre-registered threshold)' if passed else ''}")


def cmd_assign(a):
    entries = read_ledger(a.ledger)
    st = trial_state(entries, a.trial)
    if st.get("protocol") == "rng_precog":
        sys.exit("rng_precog trials skip 'assign'; run 'resolve'")
    require(st, "assigned")
    labels = list(st["candidates"])
    secrets.SystemRandom().shuffle(labels)
    mapping = dict(zip(st["outcomes"], labels))
    pred = next(o for o, lab in mapping.items() if lab == st["judge_top_label"])
    append(a.ledger, {"step": "assigned", "trial_id": a.trial, "mapping": mapping,
                      "predicted_outcome": None if st.get("pass") else pred})
    print(f"mapping {mapping}; prediction: {'PASS' if st.get('pass') else pred}")


def cmd_resolve(a):
    entries = read_ledger(a.ledger)
    st = trial_state(entries, a.trial)
    if st.get("protocol") == "rng_precog":
        if "judged" not in st["steps"] or "resolved" in st["steps"]:
            sys.exit("error: judge first; resolve only once")
        fb = secrets.choice(list(st["candidates"]))
        actual = fb
    else:
        require(st, "resolved")
        if a.outcome not in st["outcomes"]:
            sys.exit(f"error: outcome must be one of {st['outcomes']}")
        actual = a.outcome
        fb = st["mapping"][actual]
    hit = int(st["judge_top_label"] == fb)
    append(a.ledger, {"step": "resolved", "trial_id": a.trial, "actual_outcome": actual,
                      "feedback_label": fb, "rank_of_feedback_target": st["ranks"][fb],
                      "hit": hit, "source": a.source})
    print(f"feedback target ({fb}): {st['candidates'][fb]['file']}  -> {'HIT' if hit else 'miss'}"
          f"{' (pass: not scored)' if st.get('pass') else ''}")


def cmd_export(a):
    entries = read_ledger(a.ledger)
    tids = sorted({e["trial_id"] for e in entries if "trial_id" in e})
    rows = []
    for t in tids:
        st = trial_state(entries, t)
        if "resolved" not in st["steps"]:
            continue
        row = {"trial_id": t, "protocol": st["protocol"], "viewer_id": st.get("viewer_id"),
               "judge_method": st.get("judge_method"), "n_candidates": st["k"],
               "event": st.get("event"), "tasked_utc": st.get("tasked_utc"),
               "session_locked_utc": st.get("session_locked_utc"),
               "judged_utc": st.get("judged_utc"), "resolved_utc": st.get("resolved_utc"),
               "feedback_label": st["feedback_label"], "judge_top_label": st["judge_top_label"],
               "rank_of_feedback_target": st["rank_of_feedback_target"],
               "scores_json": json.dumps(st.get("scores") or {}),
               "predicted_outcome": st.get("predicted_outcome"), "actual_outcome": st["actual_outcome"],
               "pass": st.get("pass", 0), "hit": st["hit"], "confidence": st.get("confidence")}
        row.update(st.get("conditions") or {})
        rows.append(row)
    if not rows:
        sys.exit("no resolved trials")
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} resolved trials -> {a.out}")


def cmd_verify(a):
    entries = read_ledger(a.ledger)
    prev, bad = "0" * 64, 0
    for i, e in enumerate(entries):
        h = e.pop("hash")
        if e["prev_hash"] != prev or hashlib.sha256(json.dumps(e, sort_keys=True, ensure_ascii=False).encode()).hexdigest() != h:
            print(f"  entry {i} ({e.get('trial_id')} {e.get('step')}): BROKEN")
            bad += 1
        e["hash"] = h
        prev = h
    for t in sorted({e["trial_id"] for e in entries if "trial_id" in e}):
        steps = [e["step"] for e in entries if e.get("trial_id") == t]
        idx = [ORDER.index(s) for s in steps]
        if idx != sorted(idx):
            print(f"  trial {t}: steps out of order {steps}")
            bad += 1
    print("ledger OK" if not bad else f"{bad} problem(s)")
    sys.exit(1 if bad else 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", default=LEDGER)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init-pool"); p.add_argument("dir"); p.add_argument("--pool", default="pool.json"); p.set_defaults(f=cmd_init_pool)
    p = sub.add_parser("new-trial")
    p.add_argument("--protocol", choices=["arv_binary", "arv_multi", "rng_precog"], default="rng_precog")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--outcomes", default="")
    p.add_argument("--event", default="future crypto-random draw")
    p.add_argument("--viewer", default="V1")
    p.add_argument("--conditions", default="", help="e.g. cond_meditation=1,cond_breathing=0")
    p.add_argument("--pass-margin", type=float, default=0.0, help="pre-registered score margin for a pass")
    p.set_defaults(f=cmd_new_trial)
    p = sub.add_parser("lock-session"); p.add_argument("trial"); p.add_argument("files", nargs="+")
    p.add_argument("--confidence", type=int, default=None); p.set_defaults(f=cmd_lock)
    p = sub.add_parser("draw"); p.add_argument("trial"); p.add_argument("--pool", default="pool.json")
    p.add_argument("--no-reuse", type=int, default=10, help="exclude targets used in the last N trials"); p.set_defaults(f=cmd_draw)
    p = sub.add_parser("judge"); p.add_argument("trial"); p.add_argument("--ranks", required=True)
    p.add_argument("--scores", default="", help='JSON, e.g. {"A":0.31,"B":0.27}')
    p.add_argument("--method", default="human_blind"); p.set_defaults(f=cmd_judge)
    p = sub.add_parser("assign"); p.add_argument("trial"); p.set_defaults(f=cmd_assign)
    p = sub.add_parser("resolve"); p.add_argument("trial"); p.add_argument("--outcome", default="")
    p.add_argument("--source", default="", help="where the outcome was read (URL / data vendor)"); p.set_defaults(f=cmd_resolve)
    p = sub.add_parser("export"); p.add_argument("--out", default="trials.csv"); p.set_defaults(f=cmd_export)
    p = sub.add_parser("verify"); p.set_defaults(f=cmd_verify)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
