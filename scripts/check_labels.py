"""Sanity check: ground-truth etiketleri notaya geri çevirip JAMS ile karşılaştırır.

Etiket üretimi doğruysa F1 ~ 1.0 çıkmalı. Ayrıca --plot ile birkaç kaydın
CQT'si ve etiketleri üst üste çizilir (hizalamayı gözle kontrol için).

Kullanım:
  python scripts/check_labels.py
  python scripts/check_labels.py --plot 00_BN1-129-Eb_comp
"""
import argparse
import sys
from pathlib import Path

import jams
import mir_eval
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.labels import OPEN_STRINGS, tab_to_notes  # noqa: E402


def jams_notes(jam, num_frets):
    iv, pitch, string = [], [], []
    for s, ann in enumerate(jam.search(namespace="note_midi")):
        for n in ann.data:
            fret = int(round(n.value)) - OPEN_STRINGS[s]
            if 0 <= fret < num_frets:
                iv.append((n.time, n.time + n.duration))
                pitch.append(int(round(n.value)))
                string.append(s)
    return np.array(iv).reshape(-1, 2), np.array(pitch), np.array(string)


def prf(ref_iv, ref_p, est_iv, est_p):
    # mir_eval Hz bekler; offset'i yok say, onset toleransı 50 ms (standart)
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_iv, mir_eval.util.midi_to_hz(ref_p), est_iv, mir_eval.util.midi_to_hz(est_p),
        offset_ratio=None)
    return p, r, f


def plot(tid, processed, out_png, sr, hop):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(processed / f"{tid}.npz")
    cqt, tab = np.log1p(d["cqt"]), d["tab"]
    T = min(len(cqt), int(10 * sr / hop))  # ilk 10 saniye
    t = np.arange(T) * hop / sr
    fig, ax = plt.subplots(figsize=(14, 6))
    # CQT bin 0 = C1 (MIDI 24), oktav başına 24 bin -> MIDI = 24 + bin/2
    ax.imshow(cqt[:T].T, origin="lower", aspect="auto", cmap="magma",
              extent=[0, t[-1], 24 - 0.25, 24 + cqt.shape[1] / 2 - 0.25])
    for s in range(6):
        on = tab[:T, s] > 0
        midi = OPEN_STRINGS[s] + tab[:T, s].astype(int) - 1
        ax.scatter(t[on], midi[on], s=3, label=f"tel {s}")
    ax.set_ylim(35, 100)
    ax.set_xlabel("saniye"); ax.set_ylabel("MIDI")
    ax.set_title(f"{tid}: CQT + etiketler (noktalar notanın temel frekansında olmalı)")
    ax.legend(loc="upper right", markerscale=4)
    fig.tight_layout(); fig.savefig(out_png, dpi=110)
    print("kaydedildi:", out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(ROOT / "data/processed"))
    ap.add_argument("--raw", default=str(ROOT / "data/raw/guitarset"))
    ap.add_argument("--plot", nargs="*", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop, nf = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"], cfg["labels"]["num_frets"]
    processed = Path(args.processed)

    if args.plot is not None:
        out = ROOT / "notebooks/figures"; out.mkdir(parents=True, exist_ok=True)
        for tid in args.plot:
            plot(tid, processed, out / f"align_{tid}.png", sr, hop)
        return

    pitch_f, tab_f, worst = [], [], []
    for f in sorted(processed.glob("*.npz")):
        d = np.load(f)
        jam = jams.load(str(Path(args.raw) / "annotation" / f"{f.stem}.jams"))
        r_iv, r_p, r_s = jams_notes(jam, nf)
        e_iv, e_p, e_s, _ = tab_to_notes(d["tab"], sr, hop, onset=d["onset"])
        _, _, fp = prf(r_iv, r_p, e_iv, e_p)
        # tab F1: tel bilgisini pitch'e kodla, böylece yanlış teldeki nota eşleşmez
        _, _, ft = prf(r_iv, r_p + 100 * r_s, e_iv, e_p + 100 * e_s)
        pitch_f.append(fp); tab_f.append(ft); worst.append((ft, f.stem))
    print(f"{len(tab_f)} kayıt | pitch F1 ort {np.mean(pitch_f):.4f} min {np.min(pitch_f):.4f} "
          f"| tab F1 ort {np.mean(tab_f):.4f} min {np.min(tab_f):.4f}")
    print("en düşük 5:", sorted(worst)[:5])


if __name__ == "__main__":
    main()
