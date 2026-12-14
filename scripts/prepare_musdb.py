"""MUSDB18 7 sn örnek setinden eşlik kanallarını (davul, bas, vokal) çıkarır.

Şarkı karışımı augmentation'ı için kullanılır: GuitarSet gitarının üstüne gerçek davul, bas
ve vokal eklenir, etiketler (gitarın tabı) değişmez. "other" kanalı kullanılmaz; içinde
başka gitarlar olabilir ve model etiketsiz gitar sesi duymamalı.

Kaynak: SiSEC18-MUS 7s Excerpts (MUSDB18-7-STEMS.zip, CC-BY-4.0)
  https://zenodo.org/records/3270814
Zip'i data/musdb7/zip/ altına koyup açın (data/musdb7/extracted/...), sonra:
  python scripts/prepare_musdb.py
Çıktı: data/musdb7/stems_train.npz, stems_test.npz (22050 Hz mono, kanal başına liste).
MUSDB'nin kendi train/test bölünmesi korunur: eğitimde train, değerlendirmede test eşlikleri.
"""
import subprocess
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data/musdb7"
STREAMS = {"drums": 1, "bass": 2, "vocals": 4}     # stem.mp4 akış sırası: mix, drums, bass, other, vocals


def decode(path, stream, sr):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:{stream}",
                          "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def main():
    sr = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))["audio"]["sample_rate"]
    files = sorted((DIR / "extracted").rglob("*.stem.mp4"))
    if not files:
        raise SystemExit(f"{DIR / 'extracted'} altında .stem.mp4 yok")
    for split in ("train", "test"):
        fs = [f for f in files if split in [p.lower() for p in f.parts]]
        out = {k: [] for k in STREAMS}
        names = []
        for f in fs:
            for k, s in STREAMS.items():
                out[k].append(decode(f, s, sr))
            names.append(f.name.replace(".stem.mp4", ""))
        np.savez_compressed(DIR / f"stems_{split}.npz", names=np.array(names),
                            **{k: np.array(v, dtype=object) for k, v in out.items()})
        print(f"{split}: {len(fs)} şarkı")


if __name__ == "__main__":
    main()
