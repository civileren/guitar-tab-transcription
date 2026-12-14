"""Hoparlörden yeniden kaydedilmiş telefon kayıtlarını değerlendirir (gerçek telefon testi).

Adımlar:
  1. Kayıttaki baş ve son bip bulunur -> liste zamanı ile kayıt zamanı arasında
     doğrusal eşleme (kayma + saat farkı).
  2. Her parça için onset zarfı çapraz korelasyonuyla ±150 ms içinde ince hizalama.
  3. Parçanın kayıttaki sesinden CQT çıkarılır, etiketler GuitarSet'ten aynı
     frame aralığı için alınır.
  4. Her parça, o oyuncuyu eğitimde görmemiş fold modeliyle değerlendirilir.

Karşılaştırma için "temiz" koşul: aynı parçalar, playlist.wav'ın kendisinden (hoparlör ve
telefon yok). Böylece fark sadece hoparlör + oda + telefon zincirinden gelir.

Kullanım:
  python scripts/make_rerecord_playlist.py          # bir kere
  python scripts/eval_rerecord.py --out results/rerecord.json
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.data.features import compute_cqt  # noqa: E402
from src.eval.metrics import frame_metrics, note_metrics  # noqa: E402
from src.eval.playability import playability  # noqa: E402
from src.models.crnn import CRNN  # noqa: E402
from src.models.tabcnn import TabCNN  # noqa: E402

PL = ROOT / "data/phone_real"
PAD = 43              # CQT için parçanın iki yanında bırakılan frame (~1 sn)
MODELS = {            # ad -> (çalışma klasörü, tür)
    "TabCNN": ("runs/tabcnn/20261130-174830", "tabcnn"),
    "CRNN": ("runs/crnn/20261205-133921", "crnn"),
    "CRNN + playability": ("runs/crnn_play5/20261205-203925", "crnn"),
    "CRNN + playability + aug": ("models/crnn_play5_aug", "crnn"),
}
_EQ = sorted((ROOT / "runs/crnn_play5_augeq").glob("*/results.json"))
if _EQ:   # spektral eğimli augmentation ile eğitilmiş model (varsa en yenisi)
    MODELS["CRNN + playability + aug + EQ"] = (str(_EQ[-1].parent.relative_to(ROOT)), "crnn")
KEYS = ["pitch_f", "tab_f", "tdr", "note_pitch_f", "note_tab_f", "span_ok", "move_per_sec"]


def load_any(path, sr):
    """m4a gibi soundfile'ın okuyamadığı biçimleri ffmpeg ile çözer."""
    import subprocess
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).astype(np.float64)


def find_beeps(y, sr, f=1000.0):
    """1 kHz saf ton olan kısımların ilk ve son başlangıcı (sn)."""
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    band = (freqs > f - 30) & (freqs < f + 30)
    ratio = S[band].sum(0) / (S.sum(0) + 1e-12)
    loud = S.sum(0) > 1e-3 * S.sum(0).max()
    on = (ratio > 0.6) & loud
    idx = np.flatnonzero(on)
    if len(idx) < 4:
        raise RuntimeError("bip bulunamadı")
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 4) + 1)
    runs = [r for r in runs if len(r) >= 5]             # en az ~60 ms
    t = librosa.frames_to_time([r[0] for r in runs], sr=sr, hop_length=256)
    return float(t[0]), float(t[-1])


def onset_env(y, sr, hop=64):
    return librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)


def refine(ref, rec, sr, guess, dur, max_lag=0.15, hop=64):
    """rec'te ref[0:dur] parçasının başlangıcını guess çevresinde arar."""
    a = int(guess * sr)
    e_ref = onset_env(ref, sr, hop)
    lo = max(a - int(max_lag * sr), 0)
    seg = rec[lo: a + int((dur + max_lag) * sr)]
    e_rec = onset_env(seg, sr, hop)
    n = len(e_ref)
    best, best_l = -np.inf, 0
    for l in range(0, len(e_rec) - n + 1):
        c = np.dot(e_ref, e_rec[l:l + n])
        if c > best:
            best, best_l = c, l
    return (lo + best_l * hop) / sr


def segment_cqt(y, sr, start, n_frames, cfg):
    """start (sn) anından itibaren n_frames frame; iki yanda PAD frame bağlam."""
    hop = cfg["cqt"]["hop_length"]
    a = int(round(start * sr)) - PAD * hop
    b = a + (n_frames + 2 * PAD) * hop
    seg = y[max(a, 0):b]
    if a < 0:
        seg = np.pad(seg, (-a, 0))
    seg = np.pad(seg, (0, max(0, b - a - len(seg))))
    seg = librosa.util.normalize(seg)
    c = compute_cqt(seg, sr, hop, cfg["cqt"]["n_bins"], cfg["cqt"]["bins_per_octave"])
    return c[: n_frames + 2 * PAD]


@torch.no_grad()
def run_model(kind, path, player, cqt, device):
    if kind == "tabcnn":
        from train_tabcnn import predict as tabcnn_predict
        m = TabCNN().to(device)
        m.load_state_dict(torch.load(ROOT / path / f"fold{player}.pt", map_location=device))
        x = torch.from_numpy(cqt).to(device)
        centers = torch.arange(PAD, len(cqt) - PAD, device=device)
        offsets = torch.arange(-4, 5, device=device)
        return tabcnn_predict(m, x, centers, offsets), None
    args = json.load(open(ROOT / path / "results.json"))["args"]
    m = CRNN(use_rnn=not args.get("no_rnn", False)).to(device)
    m.load_state_dict(torch.load(ROOT / path / f"fold{player}.pt", map_location=device))
    m.eval()
    tab, onset = m(torch.from_numpy(np.log1p(cqt)).to(device)[None, None])
    tab = tab[0].argmax(-1).cpu().numpy()[PAD:-PAD]
    onset = (torch.sigmoid(onset[0]) > 0.5).cpu().numpy()[PAD:-PAD]
    return tab, (onset if args.get("onset_weight", 1.0) > 0 else None)


def score(items, sr, hop):
    """items: [(pred, onset, gt_tab, gt_onset)] -> metrik sözlüğü."""
    res = frame_metrics(np.concatenate([i[0] for i in items]),
                        np.concatenate([i[2] for i in items]))
    notes = [note_metrics(p, g, sr, hop, pred_onset=o, gt_onset=go) for p, o, g, go in items]
    play = [playability(p, sr, hop) for p, *_ in items]
    for k in ("note_pitch_f", "note_tab_f"):
        res[k] = float(np.mean([n[k] for n in notes]))
    for k in ("span_ok", "move_per_sec"):
        res[k] = float(np.mean([q[k] for q in play]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", nargs="*", default=["yakin", "uzak"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = json.load(open(PL / "playlist.json", encoding="utf-8"))
    ref, _ = librosa.load(PL / "playlist.wav", sr=sr, mono=True)

    conditions = {"temiz (playlist)": (ref, lambda t: t)}
    align_info = {}
    for name in args.recordings:
        path = next((PL / "raw").glob(f"{name}.*"))
        rec = load_any(path, sr)
        b0, b1 = find_beeps(rec, sr)
        rate = (b1 - b0) / (man["beep_end"] - man["beep_start"])
        align_info[name] = {"file": path.name, "beep_start": b0, "beep_end": b1,
                            "rate": rate, "clips": []}
        print(f"{name}: bip {b0:.3f} sn ve {b1:.3f} sn, saat oranı {rate:.6f}")
        conditions[name] = (rec, lambda t, b0=b0, rate=rate: b0 + (t - man["beep_start"]) * rate)

    results, per_clip = {}, {}
    for cname, (y, tmap) in conditions.items():
        preds = {m: [] for m in MODELS}
        for c in man["clips"]:
            d = np.load(ROOT / "data/processed" / f"{c['track']}.npz")
            f0 = int(np.ceil(c["src_start"] * sr / hop))
            n = int(np.floor((c["src_start"] + c["dur"]) * sr / hop)) - f0 - 1
            t0 = f0 * hop / sr                                   # kaynak zamanı
            pl_t = c["playlist_start"] + (t0 - c["src_start"])   # liste zamanı
            if cname in align_info:
                guess = tmap(c["playlist_start"])
                pl_ref = ref[int(c["playlist_start"] * sr): int((c["playlist_start"] + c["dur"]) * sr)]
                start = refine(pl_ref, y, sr, guess, c["dur"])
                align_info[cname]["clips"].append(
                    {"track": c["track"], "beep_guess": guess, "refined": start,
                     "diff_ms": 1000 * (start - guess)})
                rec_t = start + (t0 - c["src_start"])
            else:
                rec_t = pl_t
            cqt = segment_cqt(y, sr, rec_t, n, cfg)
            gt, go = d["tab"][f0:f0 + n].astype(np.int64), d["onset"][f0:f0 + n]
            for mname, (mpath, kind) in MODELS.items():
                p, o = run_model(kind, mpath, c["player"], cqt, device)
                preds[mname].append((p, o, gt, go))
        results[cname] = {}
        for mname in MODELS:
            results[cname][mname] = score(preds[mname], sr, hop)
            per_clip.setdefault(cname, {})[mname] = [
                frame_metrics(p, g)["tab_f"] for p, _, g, _ in preds[mname]]

    for cname, r in results.items():
        print(f"\n== {cname}")
        print(f"{'model':28s}" + "".join(f"{k:>14s}" for k in KEYS))
        for mname, m in r.items():
            print(f"{mname:28s}" + "".join(f"{m[k]:14.3f}" for k in KEYS))
    for name, a in align_info.items():
        diffs = [c["diff_ms"] for c in a["clips"]]
        print(f"{name}: ince hizalama düzeltmesi {np.mean(diffs):+.1f} ms ort, "
              f"{np.min(diffs):+.1f}..{np.max(diffs):+.1f} ms")
    if args.out:
        json.dump({"clips": [c["track"] for c in man["clips"]], "alignment": align_info,
                   "results": results, "per_clip_tab_f": per_clip},
                  open(args.out, "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
