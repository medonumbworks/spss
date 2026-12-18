"""Neovisna referentna implementacija (numpy) točnog evaluatora — služi samo za provjeru evaluator.c.

Ne dijeli kod s evaluator.c: glavna izvlačenja generira itertools.combinations, pogotke broji
np.bitwise_count, a razrede i iznose računa izravno iz definicije razreda.
"""
import itertools

import numpy as np

CLASS = np.array([
    [0, 0, 0],
    [0, 0, 11],
    [0, 12, 8],
    [10, 9, 7],
    [6, 5, 4],
    [3, 2, 1],
], dtype=np.int64)

_MASKS = None


def main_masks():
    global _MASKS
    if _MASKS is None:
        combos = np.array(list(itertools.combinations(range(50), 5)), dtype=np.uint64)
        m = np.zeros(len(combos), dtype=np.uint64)
        for k in range(5):
            m |= np.left_shift(np.uint64(1), combos[:, k])
        _MASKS = m
    return _MASKS


def euro_pairs():
    return list(itertools.combinations(range(12), 2))


def reference_eval(rows, prizes_cents, threshold_cents):
    masks = main_masks()
    nl = len(rows)
    L = np.zeros(nl, dtype=np.uint64)
    for i, (main, _) in enumerate(rows):
        for x in main:
            L[i] |= np.uint64(1) << np.uint64(x - 1)
    mT = np.empty((nl, len(masks)), dtype=np.uint8)
    for i in range(nl):
        mT[i] = np.bitwise_count(masks & L[i])
    pairs = euro_pairs()
    prize_by_class = np.zeros(13, dtype=np.int64)
    prize_by_class[1:] = prizes_cents
    capped = np.minimum(prize_by_class, threshold_cents).astype(np.int32)   # dovoljno za usporedbu s pragom
    # tablice po e: m -> razred, iznos (ograničen), zastavica
    cls_e = [CLASS[:, e] for e in range(3)]
    amt_e = [capped[CLASS[:, e]] for e in range(3)]
    flg_e = [np.where(CLASS[:, e] > 0, np.left_shift(1, CLASS[:, e]), 0).astype(np.uint16) for e in range(3)]
    res = {"any": 0, "hi": 0, "iv": 0, "jackpot": 0, "ret": 0, "presence": [0] * 12}
    sure = np.uint16((1 << 1) | (1 << 2) | (1 << 3))
    himask = np.uint16(0xFE)
    ivmask = np.uint16((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4))
    for (qa, qb) in pairs:
        tot = np.zeros(len(masks), dtype=np.int32)
        fl = np.zeros(len(masks), dtype=np.uint16)
        for i, (_, euro) in enumerate(rows):
            e = int((qa + 1) in euro) + int((qb + 1) in euro)
            col = mT[i]
            tot += amt_e[e][col]
            fl |= flg_e[e][col]
        res["any"] += int(np.count_nonzero(fl))
        res["hi"] += int(np.count_nonzero(fl & himask))
        res["iv"] += int(np.count_nonzero(fl & ivmask))
        res["jackpot"] += int(np.count_nonzero(fl & np.uint16(2)))
        res["ret"] += int(np.count_nonzero((tot >= threshold_cents) | ((fl & sure) != 0)))
        for c in range(1, 13):
            res["presence"][c - 1] += int(np.count_nonzero(fl & np.uint16(1 << c)))
    return res
