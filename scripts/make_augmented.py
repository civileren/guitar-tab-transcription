"""Augment edilmiş CQT'leri bir kere hesaplayıp diske yazar (etiketler değişmez).

  --mode train: her kayıt için --copies adet rastgele augment edilmiş kopya
                -> data/processed_aug/<track>__a<k>.npz   (sadece cqt)
  --mode train_mix: train gibi, ayrıca kopyaların bir kısmına MUSDB18 train şarkılarından
                davul/bas/vokal eklenir -> data/processed_aug_mix/  (önce prepare_musdb.py)
  --mode phone: sabit "telefon" test koşulu
                -> data/processed_phone/<track>.npz       (sadece cqt)

Her kayıt kendi seed'iyle işlenir (kayıt adından türetilir), sonuçlar tekrarlanabilir.
Telefon koşulu eğitim kopyalarından farklı bir seed ailesi kullanır.

Kullanım:
  python scripts/make_augmented.py --mode train --copies 2
  python scripts/make_augmented.py --mode phone
"""
import argparse
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.augment import phone_condition, random_augment  # noqa: E402
from src.data.features import compute_cqt, load_audio  # noqa: E402

RAW = ROOT / "data/raw/guitarset"
_BANK = None


def bank(split="train"):
    """MUSDB18 eşlik kanalları (işlem başına bir kere yüklenir)."""
    global _BANK
    if _BANK is None:
        d = np.load(ROOT / f"data/musdb7/stems_{split}.npz", allow_pickle=True)
        _BANK = {k: list(d[k]) for k in ("drums", "bass", "vocals")}
    return _BANK
CFG = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))


def work(job):
    tid, mode, copies, out = job
    sr, c = CFG["audio"]["sample_rate"], CFG["cqt"]
    n_ref = len(np.load(ROOT / "data/processed" / f"{tid}.npz")["tab"])
    y = load_audio(RAW / "audio_mono-mic" / f"{tid}_mic.wav", sr)
    seed = zlib.crc32(tid.encode())
    outs = []
    if mode in ("train", "train_eq", "train_mix"):
        for k in range(copies):
            outs.append((out / f"{tid}__a{k}.npz",
                         random_augment(y, sr, np.random.default_rng([seed, k]),
                                        eq=mode == "train_eq",
                                        bank=bank() if mode == "train_mix" else None)))
    else:
        outs.append((out / f"{tid}.npz", phone_condition(y, sr, np.random.default_rng([seed, 999]))))
    for dst, ya in outs:
        cqt = compute_cqt(ya, sr, c["hop_length"], c["n_bins"], c["bins_per_octave"])
        assert len(cqt) == n_ref, (tid, len(cqt), n_ref)
        np.savez_compressed(dst, cqt=cqt)
    return tid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "train_eq", "train_mix", "phone"], required=True)
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = ROOT / {"train": "data/processed_aug", "train_eq": "data/processed_aug_eq",
                  "train_mix": "data/processed_aug_mix",
                  "phone": "data/processed_phone"}[args.mode]
    out.mkdir(parents=True, exist_ok=True)
    tids = sorted(p.stem for p in (ROOT / "data/processed").glob("*.npz"))
    jobs = [(t, args.mode, args.copies, out) for t in tids]
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, jobs), 1):
            if i % 30 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print("Bitti:", out)


if __name__ == "__main__":
    main()
