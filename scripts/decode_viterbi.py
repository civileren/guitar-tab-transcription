"""Eğitilmiş bir CRNN çalışmasına Viterbi el hareketi çözümlemesi uygular.

Her fold için kaydedilmiş model (fold<k>.pt) yüklenir, olasılıklar yeniden hesaplanır.
lam (el hareketi cezası) bütün fold'ların DOĞRULAMA kayıtlarında seçilir (eğitimdekiyle
aynı: eğitim kayıtlarının her 10'undan biri); test oyuncusu seçimde kullanılmaz.

Kullanım:
  python scripts/decode_viterbi.py runs/crnn_play5/<zaman> --out results/crnn_play5_viterbi.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.data.dataset import split_track_ids  # noqa: E402
from src.data.labels import OPEN_STRINGS  # noqa: E402
from src.decode.viterbi import viterbi_decode  # noqa: E402
from src.models.crnn import CRNN  # noqa: E402
from train_crnn import KEYS, evaluate, load_tracks  # noqa: E402

LAMBDAS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


@torch.no_grad()
def log_probs(model, tracks):
    model.eval()
    out = {}
    for tr in tracks:
        tab, onset = model(tr["cqt"][None, None])
        out[tr["id"]] = (tab[0].log_softmax(-1).cpu().numpy(),
                         (torch.sigmoid(onset[0]) > 0.5).cpu().numpy())
    return out


def remap_onsets(argmax, decoded, onset):
    """Onset head tel başına onset verir. Viterbi bir notayı başka tele taşıdıysa,
    onset de o perdeyle birlikte yeni tele taşınır."""
    out = np.zeros_like(onset)
    for t in np.nonzero(onset.any(axis=1) & (argmax != decoded).any(axis=1))[0]:
        by_pitch = {OPEN_STRINGS[s] + argmax[t, s] - 1: onset[t, s]
                    for s in range(6) if argmax[t, s] > 0}
        for s in range(6):
            if decoded[t, s] > 0:
                out[t, s] = by_pitch.get(OPEN_STRINGS[s] + decoded[t, s] - 1, False)
    same = (argmax == decoded).all(axis=1)
    out[same] = onset[same]
    return out


def decode_all(probs, lam):
    preds = {}
    for tid, (logp, onset) in probs.items():
        am = logp.argmax(-1)
        dec = viterbi_decode(logp, lam)
        preds[tid] = (dec, remap_onsets(am, dec, onset))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    train_args = json.load(open(run / "results.json"))["args"]
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_onset = train_args["onset_weight"] > 0
    processed = ROOT / "data/processed"

    folds = sorted(int(p.stem[4:]) for p in run.glob("fold?.pt"))
    val_probs, test_probs, val_tracks, test_tracks = {}, {}, {}, {}
    for k in folds:
        model = CRNN(use_rnn=not train_args["no_rnn"]).to(device)
        model.load_state_dict(torch.load(run / f"fold{k}.pt", map_location=device))
        train_all = split_track_ids(processed, "train", k)
        val_tracks[k] = load_tracks(train_all[::10], device)
        test_tracks[k] = load_tracks(split_track_ids(processed, "test", k), device)
        val_probs[k] = log_probs(model, val_tracks[k])
        test_probs[k] = log_probs(model, test_tracks[k])

    # 1) lam'ı doğrulamada seç
    t0 = time.time()
    val_scores = {}
    for lam in LAMBDAS:
        fs = [evaluate(decode_all(val_probs[k], lam), val_tracks[k], sr, hop,
                       use_onset=use_onset) for k in folds]
        val_scores[lam] = {m: float(np.mean([f[m] for f in fs]))
                           for m in ("tab_f", "note_tab_f", "span_ok", "move_per_sec")}
        print(f"val lam {lam:<5} " + " ".join(f"{m} {v:.3f}" for m, v in val_scores[lam].items()),
              f"({time.time() - t0:.0f} sn)", flush=True)
    best_lam = max(LAMBDAS, key=lambda lam: val_scores[lam]["tab_f"])
    print("seçilen lam:", best_lam, flush=True)

    # 2) test: argmax (lam=0) ve seçilen lam
    results = {"lam": best_lam, "val": {str(k): v for k, v in val_scores.items()}}
    for name, lam in (("argmax", 0.0), ("viterbi", best_lam)):
        res = {f"fold{k}": evaluate(decode_all(test_probs[k], lam), test_tracks[k], sr, hop,
                                    use_onset=use_onset) for k in folds}
        fl = list(res.values())
        res["mean"] = {m: float(np.mean([r[m] for r in fl])) for m in KEYS}
        res["std"] = {m: float(np.std([r[m] for r in fl])) for m in KEYS}
        results[name] = res
        print(f"\nTEST {name} (lam={lam})")
        for m in KEYS:
            print(f"  {m:13s} {res['mean'][m]:.3f} ± {res['std'][m]:.3f}")
    if args.out:
        json.dump({"run_dir": run.name, **results}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
