"""TabCNN baseline'ını oyuncuya göre bölünmüş GuitarSet'te eğitir ve değerlendirir.

Orijinal deneyle aynı ayarlar: 8 epoch, batch 128, Adadelta (lr 1.0),
her tel için ayrı cross-entropy'nin toplamı, doğrulama seti / early stopping
yok. Her fold'da bir oyuncu test edilir, diğer beşiyle eğitilir.

Kullanım:
  python scripts/train_tabcnn.py --folds 5          # sadece test oyuncusu 5
  python scripts/train_tabcnn.py                    # 6 fold'un hepsi

Çıktılar: runs/tabcnn/<zaman>/
  fold<k>.pt            model ağırlıkları
  fold<k>_pred.npz      test tahminleri (kayıt başına)
  results.json          fold başına ve ortalama metrikler
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import load_context_frames, split_track_ids  # noqa: E402
from src.eval.metrics import frame_metrics, note_metrics  # noqa: E402
from src.models.tabcnn import TabCNN  # noqa: E402

KEYS = ["pitch_p", "pitch_r", "pitch_f", "tab_p", "tab_r", "tab_f", "tdr",
        "note_pitch_f", "note_tab_f"]


def windows(cqt, centers, idx, offsets):
    """(B,) indeks -> (B, 1, n_bins, context) girdi."""
    x = cqt[centers[idx][:, None] + offsets[None, :]]   # (B, context, n_bins)
    return x.transpose(1, 2).unsqueeze(1)


@torch.no_grad()
def predict(model, cqt, centers, offsets, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(centers), batch):
        idx = torch.arange(i, min(i + batch, len(centers)), device=cqt.device)
        out.append(model(windows(cqt, centers, idx, offsets)).argmax(-1))
    return torch.cat(out).cpu().numpy()


def run_fold(test_player, args, cfg, out_dir, device):
    processed = ROOT / "data/processed"
    train_ids = split_track_ids(processed, "train", test_player)
    test_ids = split_track_ids(processed, "test", test_player)
    half = args.context // 2
    offsets = torch.arange(-half, half + 1, device=device)

    cqt, centers, y, _ = load_context_frames(processed, train_ids, args.context)
    cqt, centers, y = (torch.from_numpy(a).to(device) for a in (cqt, centers, y))
    print(f"[fold {test_player}] eğitim: {len(train_ids)} kayıt, {len(y)} frame")

    torch.manual_seed(args.seed + test_player)
    model = TabCNN(n_bins=cqt.shape[1], context=args.context).to(device)
    # Keras 2.2 Adadelta varsayılanları: lr=1.0, rho=0.95, eps=1e-7
    opt = torch.optim.Adadelta(model.parameters(), lr=1.0, rho=0.95, eps=1e-7)
    ce = nn.CrossEntropyLoss(reduction="none")

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(y), device=device)
        tot, t0 = 0.0, time.time()
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            logits = model(windows(cqt, centers, idx, offsets))        # (B, 6, 21)
            # her tel için ayrı CE, teller toplanır, batch ortalaması alınır
            loss = ce(logits.reshape(-1, 21), y[idx].reshape(-1)).view(-1, 6).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"[fold {test_player}] epoch {ep + 1}/{args.epochs} loss {tot / len(y):.4f} "
              f"({time.time() - t0:.0f} sn)")
    torch.save(model.state_dict(), out_dir / f"fold{test_player}.pt")
    del cqt, centers, y

    # test
    cqt, centers, y, slices = load_context_frames(processed, test_ids, args.context)
    pred = predict(model, torch.from_numpy(cqt).to(device),
                   torch.from_numpy(centers).to(device), offsets)
    res = frame_metrics(pred, y)
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    # nota metrikleri kayıt başına hesaplanıp ortalanır
    notes = [note_metrics(pred[a:b], y[a:b], sr, hop) for a, b in slices.values()]
    res["note_pitch_f"] = float(np.mean([n["note_pitch_f"] for n in notes]))
    res["note_tab_f"] = float(np.mean([n["note_tab_f"] for n in notes]))
    np.savez_compressed(out_dir / f"fold{test_player}_pred.npz",
                        **{tid: pred[a:b].astype(np.int8) for tid, (a, b) in slices.items()})
    print(f"[fold {test_player}] " + " ".join(f"{k} {res[k]:.3f}" for k in KEYS))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(6)))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--context", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / "runs/tabcnn" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("cihaz:", device, "| çıktı:", out_dir)

    results = {}
    for p in args.folds:
        results[f"fold{p}"] = run_fold(p, args, cfg, out_dir, device)
        json.dump({"args": vars(args), "results": results},
                  open(out_dir / "results.json", "w"), indent=2)

    folds = list(results.values())
    mean = {k: float(np.mean([r[k] for r in folds])) for k in KEYS}
    std = {k: float(np.std([r[k] for r in folds])) for k in KEYS}
    results["mean"], results["std"] = mean, std
    json.dump({"args": vars(args), "results": results},
              open(out_dir / "results.json", "w"), indent=2)
    print("\nOrtalama (" + ", ".join(k for k in results if k.startswith("fold")) + ")")
    for k in KEYS:
        print(f"  {k:13s} {mean[k]:.3f} ± {std[k]:.3f}")


if __name__ == "__main__":
    main()
