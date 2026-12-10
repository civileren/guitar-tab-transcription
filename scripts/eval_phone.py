"""Eğitilmiş CRNN çalışmalarını simüle telefon koşulunda (data/processed_phone) değerlendirir.

Aynı test kayıtları, aynı etiketler; sadece ses bozulmuş (yankı + telefon bandı +
gürültü + kısık ses, bkz. src/data/augment.py: phone_condition).

Kullanım:
  python scripts/make_augmented.py --mode phone      # bir kere
  python scripts/eval_phone.py runs/crnn/<zaman> --out results/crnn_phone.json
  python scripts/eval_phone.py runs/tabcnn/20261130-174830 --tabcnn
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.data.dataset import load_context_frames, split_track_ids  # noqa: E402
from src.eval.metrics import frame_metrics, note_metrics  # noqa: E402
from src.eval.playability import playability  # noqa: E402
from src.models.tabcnn import TabCNN  # noqa: E402
from src.models.crnn import CRNN  # noqa: E402
from train_crnn import KEYS, PHONE_DIR, evaluate, load_tracks, predict  # noqa: E402


def eval_tabcnn(run, k, sr, hop, device, context=9):
    from train_tabcnn import predict as tabcnn_predict
    model = TabCNN().to(device)
    model.load_state_dict(torch.load(run / f"fold{k}.pt", map_location=device))
    ids = split_track_ids(ROOT / "data/processed", "test", k)
    cqt, centers, y, slices = load_context_frames(ROOT / "data/processed", ids, context,
                                                  cqt_dir=PHONE_DIR)
    offsets = torch.arange(-(context // 2), context // 2 + 1, device=device)
    pred = tabcnn_predict(model, torch.from_numpy(cqt).to(device),
                          torch.from_numpy(centers).to(device), offsets)
    res = frame_metrics(pred, y)
    notes, play = [], []
    for tid, (a, b) in slices.items():
        gt_onset = np.load(ROOT / "data/processed" / f"{tid}.npz")["onset"]
        notes.append(note_metrics(pred[a:b], y[a:b], sr, hop, gt_onset=gt_onset))
        play.append(playability(pred[a:b], sr, hop))
    for m in ("note_pitch_f", "note_tab_f"):
        res[m] = float(np.mean([n[m] for n in notes]))
    for m in ("span_ok", "move_per_sec"):
        res[m] = float(np.mean([q[m] for q in play]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tabcnn", action="store_true", help="çalışma TabCNN'e ait")
    args = ap.parse_args()
    run = Path(args.run_dir)
    targs = None if args.tabcnn else json.load(open(run / "results.json"))["args"]
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    res = {}
    for k in sorted(int(p.stem[4:]) for p in run.glob("fold?.pt")):
        if args.tabcnn:
            res[f"fold{k}"] = eval_tabcnn(run, k, sr, hop, device)
            continue
        model = CRNN(use_rnn=not targs["no_rnn"]).to(device)
        model.load_state_dict(torch.load(run / f"fold{k}.pt", map_location=device))
        tracks = load_tracks(split_track_ids(ROOT / "data/processed", "test", k), device, PHONE_DIR)
        res[f"fold{k}"] = evaluate(predict(model, tracks), tracks, sr, hop,
                                   use_onset=targs["onset_weight"] > 0)
    folds = list(res.values())
    res["mean"] = {m: float(np.mean([r[m] for r in folds])) for m in KEYS}
    res["std"] = {m: float(np.std([r[m] for r in folds])) for m in KEYS}
    for m in KEYS:
        print(f"  {m:13s} {res['mean'][m]:.3f} ± {res['std'][m]:.3f}")
    if args.out:
        json.dump({"run_dir": run.name, "condition": "phone_sim", "results": res},
                  open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
