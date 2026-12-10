"""El hareketini dikkate alan Viterbi çözümleme (proposal, "Novel Contribution" 2).

Ağ her frame ve her tel için 21 sınıflık olasılık verir. Normalde her tel için en
olası sınıf seçilir (argmax); bu, frame'leri birbirinden bağımsız çözer ve el gereksiz
yere sapı boyunca zıplayabilir.

Burada çalınan perdeler (pitch) argmax'tan alınır, ama bu perdelerin HANGİ TELDE
çalınacağı bütün parça boyunca birlikte seçilir:

  1. Aday üretme: her frame'deki perde kümesi için, her perdeyi farklı bir tele koyan
     bütün çalınabilir yerleşimler (perde 0–19) listelenir. Argmax'ın kendisi her zaman
     adaylardan biridir.
  2. Güven (emission): adayın log-olasılığı = kullanılan tellerde seçilen perdenin,
     boş tellerde "sessiz"in log-olasılıklarının toplamı.
  3. Geçiş maliyeti: lam * |el pozisyonu farkı|; el pozisyonu = basılı en düşük perde.
     Basılı perdesi olmayan (sadece açık tel / sessiz) adaylar el pozisyonunu
     bağlamaz, geçişleri ücretsizdir.
  4. Viterbi: toplam (güven - geçiş maliyeti) en büyük olan aday dizisi seçilir.

lam = 0 ise sonuç argmax ile birebir aynıdır (scripts/decode_viterbi.py bunu kontrol eder).
lam doğrulama verisinde seçilir.
"""
from functools import lru_cache
from itertools import permutations

import numpy as np

from src.data.labels import OPEN_STRINGS

NUM_FRETS = 20          # perde 0..19 -> sınıf 1..20
MAX_CANDIDATES = 16     # frame başına en güvenilir 16 aday tutulur


@lru_cache(maxsize=None)
def placements(pitches):
    """Sıralı perde (MIDI) demeti -> (C, 6) sınıf etiketleri: her perde ayrı bir telde."""
    if len(pitches) == 0:
        return np.zeros((1, 6), dtype=np.int64)
    out = set()
    for strings in permutations(range(6), len(pitches)):
        row = [0] * 6
        ok = True
        for p, s in zip(pitches, strings):
            fret = p - OPEN_STRINGS[s]
            if not 0 <= fret < NUM_FRETS:
                ok = False
                break
            row[s] = fret + 1
        if ok:
            out.add(tuple(row))
    return np.array(sorted(out), dtype=np.int64).reshape(-1, 6)


def hand_position(cands):
    """(C, 6) etiket -> (C,) basılı en düşük perde, yoksa NaN."""
    fr = np.where(cands >= 2, cands - 1, np.nan).astype(float)
    pos = np.full(len(cands), np.nan)
    has = ~np.all(np.isnan(fr), axis=1)
    pos[has] = np.nanmin(fr[has], axis=1)
    return pos


def frame_candidates(logp_t, argmax_t):
    """Bir frame için adaylar, güvenleri ve el pozisyonları."""
    pitches = tuple(sorted(OPEN_STRINGS[s] + int(argmax_t[s]) - 1
                           for s in range(6) if argmax_t[s] > 0))
    cands = placements(pitches)
    if len(cands) == 0:                      # yerleştirilemezse argmax'ı kullan
        cands = argmax_t[None].astype(np.int64)
    score = logp_t[np.arange(6), cands].sum(axis=1)
    if len(cands) > MAX_CANDIDATES:
        keep = np.argsort(-score)[:MAX_CANDIDATES]
        cands, score = cands[keep], score[keep]
    return cands, score, hand_position(cands)


def viterbi_decode(logp, lam):
    """logp (T, 6, 21) log-olasılık -> (T, 6) etiket."""
    argmax = logp.argmax(-1)
    if lam == 0:
        return argmax
    T = len(logp)
    frames = [frame_candidates(logp[t], argmax[t]) for t in range(T)]
    cands, score, pos = frames[0]
    total = score.copy()
    back = [None]
    for t in range(1, T):
        c2, s2, p2 = frames[t]
        jump = np.abs(pos[:, None] - p2[None, :])          # (önceki, şimdiki)
        jump = np.nan_to_num(jump, nan=0.0)                 # basılı perde yoksa ücretsiz
        cand_total = total[:, None] - lam * jump
        best_prev = cand_total.argmax(axis=0)
        total = cand_total[best_prev, np.arange(len(c2))] + s2
        back.append(best_prev)
        pos = p2
    # geri izleme
    out = np.zeros((T, 6), dtype=np.int64)
    k = int(total.argmax())
    for t in range(T - 1, -1, -1):
        out[t] = frames[t][0][k]
        if t > 0:
            k = int(back[t][k])
    return out
