"""Hata analizi: model nerede, neden yanılıyor?

Kaydedilmiş test tahminleri (her kayıt, onu eğitimde görmemiş fold modelinden) kullanılır.
Analizler (hepsi frame seviyesinde, test oyuncularının bütün frame'leri birleştirilerek):

1. Hata türleri: referanstaki her (tel, perde) için tahminde ne var?
     doğru            aynı tel, aynı perde
     yanlış tel       aynı ses (pitch) başka bir telde  -> tel seçimi hatası
     oktav hatası     ±12 yarım ses başka yerde
     komşu perde      ±1 ya da ±2 yarım ses
     kaçırılmış       bunların hiçbiri yok
   Fazla (yanlış pozitif) notalar da aynı şekilde sınıflanır.
2. Gruplar: oyuncu, tarz (BN, Funk, Jazz, Rock, SS), comp/solo, eşzamanlı nota sayısı.
3. Tel ve perde bölgesine göre doğruluk (recall).
4. Nota süresine göre: referans notanın frame'lerinin en az yarısında doğru (tel, perde)
   tahmin edildiyse nota "bulundu" sayılır.

Kullanım:
  python scripts/error_analysis.py runs/crnn_play5_aug/<zaman> --name crnn_play5_aug
  python scripts/error_analysis.py runs/tabcnn/20261130-174830 --name tabcnn
Çıktı: results/error_analysis_<name>.json
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.labels import OPEN_STRINGS, tab_to_notes  # noqa: E402
from src.eval.metrics import frame_metrics  # noqa: E402

OPEN = np.array(OPEN_STRINGS)
GENRES = {"BN": "Bossa Nova", "Funk": "Funk", "Jazz": "Jazz", "Rock": "Rock", "SS": "Singer-Songwriter"}
FRET_BINS = [(0, 0), (1, 4), (5, 9), (10, 14), (15, 19)]
DUR_BINS = [(0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1e9)]
CATS = ["doğru", "yanlış tel", "oktav", "komşu perde", "kaçırılmış"]
FP_CATS = ["yanlış tel", "oktav", "komşu perde", "tamamen fazla"]


def parse_id(tid):
    m = re.match(r"(\d\d)_([A-Za-z]+)\d-\d+-[A-G][#b]?_(comp|solo)$", tid)
    return {"player": m.group(1), "genre": GENRES[m.group(2)], "style": m.group(3)}


def pitches_of(tab):
    """(T, 6) -> (T, 6) MIDI perde, sessizse -1."""
    return np.where(tab > 0, OPEN[None, :] + tab - 1, -1)


def classify(ref, est):
    """ref'teki her nota için est'te ne olduğunu sınıflar. Dönüş: sayaç dict."""
    rp, ep = pitches_of(ref), pitches_of(est)
    out = defaultdict(int)
    for t, s in zip(*np.nonzero(ref > 0)):
        if est[t, s] == ref[t, s]:
            out[CATS[0]] += 1
            continue
        p, row = rp[t, s], ep[t]
        if (row == p).any():
            out["yanlış tel"] += 1
        elif ((row == p + 12) | (row == p - 12)).any():
            out["oktav"] += 1
        elif (np.abs(row[row >= 0] - p) <= 2).any():
            out["komşu perde"] += 1
        else:
            out["kaçırılmış"] += 1
    return out


def classify_fp(ref, est):
    """est'te olup ref'te aynı (tel, perde) olmayan notaları sınıflar."""
    rp, ep = pitches_of(ref), pitches_of(est)
    out = defaultdict(int)
    for t, s in zip(*np.nonzero((est > 0) & (est != ref))):
        p, row = ep[t, s], rp[t]
        if (row == p).any():
            out["yanlış tel"] += 1
        elif ((row == p + 12) | (row == p - 12)).any():
            out["oktav"] += 1
        elif (np.abs(row[row >= 0] - p) <= 2).any():
            out["komşu perde"] += 1
        else:
            out["tamamen fazla"] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]

    preds, refs, onsets = {}, {}, {}
    for f in sorted(Path(args.run_dir).glob("fold*_pred.npz")):
        d = np.load(f)
        for tid in (k for k in d.files if "__" not in k):
            g = np.load(ROOT / "data/processed" / f"{tid}.npz")
            preds[tid], refs[tid], onsets[tid] = d[tid].astype(int), g["tab"].astype(int), g["onset"]
    tids = sorted(preds)
    meta = {t: parse_id(t) for t in tids}

    # 1) hata türleri
    tp_cats, fp_cats = defaultdict(int), defaultdict(int)
    for t in tids:
        for k, v in classify(refs[t], preds[t]).items():
            tp_cats[k] += v
        for k, v in classify_fp(refs[t], preds[t]).items():
            fp_cats[k] += v
    n_ref, n_fp = sum(tp_cats.values()), sum(fp_cats.values())
    errors = {"ref_notes": n_ref, "ref": {c: tp_cats[c] / n_ref for c in CATS},
              "extra_notes": n_fp, "extra": {c: fp_cats[c] / n_fp for c in FP_CATS}}

    # 2) gruplar
    def group_metrics(key):
        groups = defaultdict(list)
        for t in tids:
            groups[meta[t][key]].append(t)
        return {g: {**{k: v for k, v in frame_metrics(np.concatenate([preds[t] for t in ts]),
                                                     np.concatenate([refs[t] for t in ts])).items()
                       if k in ("pitch_f", "tab_f", "tdr")}, "tracks": len(ts)}
                for g, ts in sorted(groups.items())}
    groups = {k: group_metrics(k) for k in ("player", "genre", "style")}

    P, R = np.concatenate([preds[t] for t in tids]), np.concatenate([refs[t] for t in tids])
    poly = (R > 0).sum(1)
    groups["polyphony"] = {}
    for lo, hi, name in ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 6, "4+")):
        m = (poly >= lo) & (poly <= hi)
        groups["polyphony"][name] = {**{k: v for k, v in frame_metrics(P[m], R[m]).items()
                                        if k in ("pitch_f", "tab_f", "tdr")}, "frames": int(m.sum())}

    # 3) tel ve perde bölgesi (recall)
    by_string = {}
    for s in range(6):
        on = R[:, s] > 0
        by_string[["E", "A", "D", "G", "B", "e"][s]] = {
            "notes": int(on.sum()), "recall": float((P[on, s] == R[on, s]).mean())}
    by_fret = {}
    fret = R - 1
    for lo, hi in FRET_BINS:
        m = (R > 0) & (fret >= lo) & (fret <= hi)
        by_fret[f"{lo}" if lo == hi else f"{lo}-{hi}"] = {
            "notes": int(m.sum()), "recall": float((P[m] == R[m]).mean())}

    # 4) nota süresi
    found = defaultdict(lambda: [0, 0])
    for t in tids:
        iv, _, strings, frets = tab_to_notes(refs[t], sr, hop, onset=onsets[t])
        for (a, b), s, fr in zip(iv, strings, frets):
            fa, fb = int(round(a * sr / hop)), max(int(round(b * sr / hop)), int(round(a * sr / hop)) + 1)
            hit = (preds[t][fa:fb, s] == fr + 1).mean() >= 0.5
            for lo, hi in DUR_BINS:
                if lo <= b - a < hi:
                    key = f"{int(lo * 1000)}-{int(hi * 1000)} ms" if hi < 1e8 else f">{int(lo * 1000)} ms"
                    found[key][0] += hit
                    found[key][1] += 1
    by_duration = {k: {"notes": n, "found": h / n} for k, (h, n) in found.items()}

    res = {"run_dir": Path(args.run_dir).name, "errors": errors, "groups": groups,
           "by_string": by_string, "by_fret": by_fret, "by_duration": by_duration}
    out = ROOT / "results" / f"error_analysis_{args.name}.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
