"""Kaydedilmiş tahminleri (runs/<model>/<zaman>/fold<k>_pred.npz) yeniden değerlendirir.

Model yeniden eğitilmeden metrik tanımı değişirse bütün modelleri aynı
ölçütle karşılaştırmak için kullanılır. Onset tahmini olan modellerde
(<track>__onset anahtarı) notalar onsetlere göre bölünür.

Kullanım:
  python scripts/eval_predictions.py runs/tabcnn/20261130-174830 --out results/tabcnn_baseline.json
  python scripts/eval_predictions.py runs/no_onset/<zaman> --ignore-onset
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import frame_metrics, note_metrics  # noqa: E402
from src.eval.playability import playability  # noqa: E402

KEYS = ["pitch_p", "pitch_r", "pitch_f", "tab_p", "tab_r", "tab_f", "tdr",
        "note_pitch_f", "note_tab_f", "span_ok", "move_per_sec"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ignore-onset", action="store_true",
                    help="onset head'i eğitilmemiş modeller için (ör. --onset-weight 0)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]

    results = {}
    for f in sorted(Path(args.run_dir).glob("fold*_pred.npz")):
        d = np.load(f)
        ids = sorted(k for k in d.files if "__" not in k)
        preds, gts, notes, play = [], [], [], []
        for tid in ids:
            g = np.load(ROOT / "data/processed" / f"{tid}.npz")
            onset = d[f"{tid}__onset"] if f"{tid}__onset" in d.files else None
            if args.ignore_onset:
                onset = None
            preds.append(d[tid])
            gts.append(g["tab"])
            notes.append(note_metrics(d[tid], g["tab"], sr, hop,
                                      pred_onset=onset, gt_onset=g["onset"]))
            play.append(playability(d[tid], sr, hop))
        res = frame_metrics(np.concatenate(preds), np.concatenate(gts))
        res["note_pitch_f"] = float(np.mean([n["note_pitch_f"] for n in notes]))
        res["note_tab_f"] = float(np.mean([n["note_tab_f"] for n in notes]))
        res["span_ok"] = float(np.mean([q["span_ok"] for q in play]))
        res["move_per_sec"] = float(np.mean([q["move_per_sec"] for q in play]))
        results[f.stem.replace("_pred", "")] = res

    folds = list(results.values())
    results["mean"] = {k: float(np.mean([r[k] for r in folds])) for k in KEYS}
    results["std"] = {k: float(np.std([r[k] for r in folds])) for k in KEYS}
    for k in KEYS:
        print(f"  {k:13s} {results['mean'][k]:.3f} ± {results['std'][k]:.3f}")
    if args.out:
        json.dump({"run_dir": Path(args.run_dir).name, "results": results},
                  open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
