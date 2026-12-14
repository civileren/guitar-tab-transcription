"""CRNN + onset head'i oyuncuya göre bölünmüş GuitarSet'te eğitir.

Her fold: bir oyuncu test, diğer beşi eğitim. Eğitim kayıtlarının her 10'undan
biri doğrulama (early stopping) için ayrılır; test oyuncusu eğitim sırasında
hiç görülmez.

Kullanım:
  python scripts/train_crnn.py                       # tam model, 6 fold
  python scripts/train_crnn.py --folds 5 --epochs 3  # hızlı deneme
  python scripts/train_crnn.py --no-rnn --name cnn_only         # ablation
  python scripts/train_crnn.py --onset-weight 0 --name no_onset # ablation
  python scripts/train_crnn.py --play-weight 1 --name crnn_play  # playability loss
  python scripts/train_crnn.py --aug 0.5 --name crnn_aug          # augmentation
                                 (önce: python scripts/make_augmented.py --mode train)

Çıktı: runs/<name>/<zaman>/  (fold<k>.pt, fold<k>_pred.npz, results.json)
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
from src.data.dataset import split_track_ids  # noqa: E402
from src.eval.metrics import frame_metrics, note_metrics  # noqa: E402
from src.eval.playability import playability  # noqa: E402
from src.models.crnn import CRNN  # noqa: E402
from src.models.losses import playability_loss  # noqa: E402

PHONE_DIR = ROOT / "data/processed_phone"
KEYS = ["pitch_p", "pitch_r", "pitch_f", "tab_p", "tab_r", "tab_f", "tdr",
        "note_pitch_f", "note_tab_f", "span_ok", "move_per_sec"]


def load_tracks(ids, device, cqt_dir=None, suffix=""):
    """cqt_dir verilirse CQT oradan (augment edilmiş / telefon), etiketler her zaman temizden."""
    out = []
    for tid in ids:
        d = np.load(ROOT / "data/processed" / f"{tid}.npz")
        cqt = np.load(Path(cqt_dir) / f"{tid}{suffix}.npz")["cqt"] if cqt_dir else d["cqt"]
        out.append({"id": tid,
                    "cqt": torch.from_numpy(np.log1p(cqt)).to(device),
                    "tab": torch.from_numpy(d["tab"].astype(np.int64)).to(device),
                    "onset": torch.from_numpy(d["onset"].astype(np.float32)).to(device)})
    return out


def sample_batch(tracks, lengths, L, B, gen):
    """Rastgele kayıt (uzunluğuyla orantılı) ve rastgele başlangıçtan L frame'lik segmentler."""
    ti = torch.multinomial(lengths, B, replacement=True, generator=gen).tolist()
    xs, ys, os_ = [], [], []
    for i in ti:
        tr = tracks[i]
        T = len(tr["tab"])
        s = int(torch.randint(0, max(T - L, 0) + 1, (1,), generator=gen))
        x, y, o = tr["cqt"][s:s + L], tr["tab"][s:s + L], tr["onset"][s:s + L]
        if len(x) < L:   # kayıt segmentten kısaysa sıfırla doldur (sessiz)
            pad = L - len(x)
            x = nn.functional.pad(x, (0, 0, 0, pad))
            y = nn.functional.pad(y, (0, 0, 0, pad))
            o = nn.functional.pad(o, (0, 0, 0, pad))
        xs.append(x)
        ys.append(y)
        os_.append(o)
    return torch.stack(xs)[:, None], torch.stack(ys), torch.stack(os_)


@torch.no_grad()
def predict(model, tracks):
    model.eval()
    preds = {}
    for tr in tracks:
        tab, onset = model(tr["cqt"][None, None])
        preds[tr["id"]] = (tab[0].argmax(-1).cpu().numpy(),
                           (torch.sigmoid(onset[0]) > 0.5).cpu().numpy())
    return preds


def evaluate(preds, tracks, sr, hop, with_notes=True, use_onset=True):
    pred = np.concatenate([preds[t["id"]][0] for t in tracks])
    gt = np.concatenate([t["tab"].cpu().numpy() for t in tracks])
    res = frame_metrics(pred, gt)
    if with_notes:
        notes = [note_metrics(preds[t["id"]][0], t["tab"].cpu().numpy(), sr, hop,
                              pred_onset=preds[t["id"]][1] if use_onset else None,
                              gt_onset=t["onset"].cpu().numpy()) for t in tracks]
        res["note_pitch_f"] = float(np.mean([n["note_pitch_f"] for n in notes]))
        res["note_tab_f"] = float(np.mean([n["note_tab_f"] for n in notes]))
    play = [playability(preds[t["id"]][0], sr, hop) for t in tracks]
    res["span_ok"] = float(np.mean([q["span_ok"] for q in play]))
    res["move_per_sec"] = float(np.mean([q["move_per_sec"] for q in play]))
    return res


def run_fold(test_player, args, sr, hop, out_dir, device):
    processed = ROOT / "data/processed"
    train_all = split_track_ids(processed, "train", test_player)
    val_ids = train_all[::10]
    train_ids = [t for t in train_all if t not in set(val_ids)]
    test_ids = split_track_ids(processed, "test", test_player)
    train, val = load_tracks(train_ids, device), load_tracks(val_ids, device)
    lengths = torch.tensor([float(len(t["tab"])) for t in train])
    if args.aug > 0:
        # augment edilmiş kopyalar ek "kayıtlar" olarak eklenir; örneklerin args.aug
        # kadarı bunlardan gelir. Doğrulama ve test temiz kalır.
        copies = [load_tracks(train_ids, device, ROOT / args.aug_dir, f"__a{k}")
                  for k in range(args.aug_copies)]
        lengths = torch.cat([lengths * (1 - args.aug)] +
                            [lengths * args.aug / args.aug_copies] * args.aug_copies)
        train = train + [t for c in copies for t in c]
    print(f"[fold {test_player}] eğitim {len(train)} kayıt, doğrulama {len(val)}, "
          f"test {len(test_ids)}", flush=True)

    torch.manual_seed(args.seed + test_player)
    gen = torch.Generator().manual_seed(args.seed + test_player)
    model = CRNN(use_rnn=not args.no_rnn).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    steps = args.steps_per_epoch

    best, best_ep, ckpt = -1.0, 0, out_dir / f"fold{test_player}.pt"
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for _ in range(steps):
            x, y, o = sample_batch(train, lengths, args.segment, args.batch_size, gen)
            tab, onset = model(x)
            # (frame, tel) başına CE ortalaması x 6 = TabCNN'deki "teller toplamı"
            loss = 6 * ce(tab.reshape(-1, 21), y.reshape(-1))
            if args.onset_weight > 0:
                loss = loss + args.onset_weight * bce(onset, o)
            if args.play_weight > 0:
                loss = loss + args.play_weight * playability_loss(tab)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
        v = evaluate(predict(model, val), val, sr, hop, with_notes=False)
        mark = ""
        if v["tab_f"] > best:
            best, best_ep, best_val, mark = v["tab_f"], ep, v, " *"
            torch.save(model.state_dict(), ckpt)
        print(f"[fold {test_player}] epoch {ep} loss {tot / steps:.3f} "
              f"val tab_f {v['tab_f']:.3f} span_ok {v['span_ok']:.3f} "
              f"({time.time() - t0:.0f} sn){mark}", flush=True)
        if ep - best_ep >= args.patience:
            break

    model.load_state_dict(torch.load(ckpt))
    test = load_tracks(test_ids, device)
    preds = predict(model, test)
    res = evaluate(preds, test, sr, hop, use_onset=args.onset_weight > 0)
    res["best_epoch"] = best_ep
    res["val"] = best_val    # ağırlık seçimi test değil doğrulama üzerinden yapılır
    if PHONE_DIR.exists():   # simüle telefon koşulu (aynı test kayıtları)
        phone = load_tracks(test_ids, device, PHONE_DIR)
        res["phone"] = evaluate(predict(model, phone), phone, sr, hop,
                                use_onset=args.onset_weight > 0)
    np.savez_compressed(out_dir / f"fold{test_player}_pred.npz",
                        **{k: v[0].astype(np.int8) for k, v in preds.items()},
                        **{f"{k}__onset": v[1] for k, v in preds.items()})
    print(f"[fold {test_player}] TEST " + " ".join(f"{k} {res[k]:.3f}" for k in KEYS),
          flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="crnn")
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(6)))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--segment", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--steps-per-epoch", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--onset-weight", type=float, default=1.0)
    ap.add_argument("--play-weight", type=float, default=0.0)
    ap.add_argument("--aug", type=float, default=0.0,
                    help="eğitim örneklerinin augment edilmiş kopyalardan gelme oranı")
    ap.add_argument("--aug-copies", type=int, default=2)
    ap.add_argument("--aug-dir", default="data/processed_aug",
                    help="augment edilmiş kopyalar (ör. data/processed_aug_eq)")
    ap.add_argument("--no-rnn", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / "runs" / args.name / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("cihaz:", device, "| çıktı:", out_dir, flush=True)

    results = {}
    for p in args.folds:
        results[f"fold{p}"] = run_fold(p, args, sr, hop, out_dir, device)
        json.dump({"args": vars(args), "results": results},
                  open(out_dir / "results.json", "w"), indent=2)
    folds = list(results.values())
    results["mean"] = {k: float(np.mean([r[k] for r in folds])) for k in KEYS}
    results["std"] = {k: float(np.std([r[k] for r in folds])) for k in KEYS}
    if all("phone" in r for r in folds):
        results["phone_mean"] = {k: float(np.mean([r["phone"][k] for r in folds])) for k in KEYS}
        results["phone_std"] = {k: float(np.std([r["phone"][k] for r in folds])) for k in KEYS}
    json.dump({"args": vars(args), "results": results},
              open(out_dir / "results.json", "w"), indent=2)
    print("\nOrtalama (" + ", ".join(k for k in results if k.startswith("fold")) + ")")
    for k in KEYS:
        print(f"  {k:13s} {results['mean'][k]:.3f} ± {results['std'][k]:.3f}"
              + (f"   telefon {results['phone_mean'][k]:.3f}" if "phone_mean" in results else ""))


if __name__ == "__main__":
    main()
