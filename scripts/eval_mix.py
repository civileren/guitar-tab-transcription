"""Şarkı karışımı testi: GuitarSet gitarı + MUSDB18 *test* şarkılarından davul, bas, vokal.

Koşullar (her GuitarSet kaydı, kayıt adından türetilen sabit seed'le):
  mix+6   gitar eşlikten 6 dB yüksek (gitar önde)
  mix0    gitar ve eşlik eşit seviyede
  ...+demucs  aynı karışım, önce Demucs (htdemucs_6s) ile gitar ayrılmış
Eşlik seslerinin hepsi MUSDB18'in test bölümünden; eğitimde kullanılan train şarkıları
burada hiç yok. Her kayıt, o oyuncuyu eğitimde görmemiş fold modeliyle değerlendirilir.

CQT'ler bir kere hesaplanıp data/processed_mix/<koşul>/ altına yazılır.

Kullanım:
  python scripts/eval_mix.py --out results/mix.json
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import librosa
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.data.augment import add_accompaniment  # noqa: E402
from src.data.features import compute_cqt, load_audio  # noqa: E402
from src.models.crnn import CRNN  # noqa: E402
from train_crnn import KEYS, evaluate, load_tracks, predict  # noqa: E402

RAW = ROOT / "data/raw/guitarset/audio_mono-mic"
CQT_DIR = ROOT / "data/processed_mix"
CONDS = {"mix+6": 6.0, "mix0": 0.0}


def build(cfg, device):
    from separate_guitar import SR as DSR, separate_array
    sr, c = cfg["audio"]["sample_rate"], cfg["cqt"]
    d = np.load(ROOT / "data/musdb7/stems_test.npz", allow_pickle=True)
    bank = {k: list(d[k]) for k in ("drums", "bass", "vocals")}
    tids = sorted(p.stem for p in (ROOT / "data/processed").glob("*.npz"))
    for name in CONDS:
        for sub in (name, name + "+demucs"):
            (CQT_DIR / sub).mkdir(parents=True, exist_ok=True)

    def cqt_of(y, n_ref):
        y = y / (np.max(np.abs(y)) + 1e-12)
        q = compute_cqt(y, sr, c["hop_length"], c["n_bins"], c["bins_per_octave"])
        assert len(q) == n_ref, (len(q), n_ref)
        return q

    for i, tid in enumerate(tids):
        if all((CQT_DIR / s / f"{tid}.npz").exists() for n in CONDS for s in (n, n + "+demucs")):
            continue
        n_ref = len(np.load(ROOT / "data/processed" / f"{tid}.npz")["tab"])
        y = load_audio(RAW / f"{tid}_mic.wav", sr)
        for name, snr in CONDS.items():
            rng = np.random.default_rng([zlib.crc32(tid.encode()), 777])   # iki koşulda aynı eşlik
            mix = add_accompaniment(y, bank, rng, snr, parts=["drums", "bass", "vocals"])
            np.savez_compressed(CQT_DIR / name / f"{tid}.npz", cqt=cqt_of(mix, n_ref))
            hi = librosa.resample(mix.astype(np.float32), orig_sr=sr, target_sr=DSR)
            g = separate_array(np.stack([hi, hi]), device)["guitar"].mean(0)
            g = librosa.resample(g, orig_sr=DSR, target_sr=sr)
            g = np.pad(g, (0, max(0, len(y) - len(g))))[:len(y)]
            np.savez_compressed(CQT_DIR / (name + "+demucs") / f"{tid}.npz", cqt=cqt_of(g, n_ref))
        if (i + 1) % 30 == 0:
            print(f"{i + 1}/{len(tids)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None,
                    help="ad=klasör; varsayılan: final model ve en yeni crnn_play5_augmix")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    build(cfg, device)

    models = {"final (play5 + aug)": "models/crnn_play5_aug"}
    mix_runs = sorted((ROOT / "runs/crnn_play5_augmix").glob("*/results.json"))
    if mix_runs:
        models["play5 + aug + şarkı karışımı"] = str(mix_runs[-1].parent.relative_to(ROOT))
    if args.models:
        models = dict(m.split("=", 1) for m in args.models)

    tids = sorted(p.stem for p in (ROOT / "data/processed").glob("*.npz"))
    conds = ["mix+6", "mix+6+demucs", "mix0", "mix0+demucs"]
    results = {}
    for mname, mdir in models.items():
        r_args = json.load(open(ROOT / mdir / "results.json"))
        clean = r_args["results"].get("mean")
        per_fold = {c: [] for c in conds}
        for k in range(6):
            m = CRNN(use_rnn=not r_args["args"].get("no_rnn", False)).to(device)
            m.load_state_dict(torch.load(ROOT / mdir / f"fold{k}.pt", map_location=device))
            ids = [t for t in tids if int(t[:2]) == k]
            for cname in conds:
                tr = load_tracks(ids, device, CQT_DIR / cname)
                per_fold[cname].append(evaluate(predict(m, tr), tr, sr, hop))
        results[mname] = {c: {key: float(np.mean([f[key] for f in v])) for key in KEYS}
                          for c, v in per_fold.items()}
        if clean:
            results[mname]["temiz"] = {key: clean[key] for key in KEYS if key in clean}

    show = ["pitch_f", "tab_f", "tdr", "note_tab_f", "span_ok"]
    for mname, r in results.items():
        print(f"\n== {mname}")
        print(f"{'koşul':16s}" + "".join(f"{k:>12s}" for k in show))
        for cname, v in r.items():
            print(f"{cname:16s}" + "".join(f"{v[k]:12.3f}" for k in show))
    if args.out:
        json.dump({"models": models, "results": results}, open(args.out, "w", encoding="utf-8"),
                  indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
