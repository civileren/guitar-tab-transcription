"""GuitarSet'in tamamı için CQT + etiketleri bir kere hesaplayıp diske yazar.

Çıktı: data/processed/<track_id>.npz
  cqt    (T, 192) float32
  tab    (T, 6)   int8   0 = sessiz, k = perde k-1
  onset  (T, 6)   uint8

Kullanım:
  python scripts/preprocess.py                 # hepsi
  python scripts/preprocess.py --limit 3       # deneme
  python scripts/preprocess.py --overwrite
"""
import argparse
import sys
from pathlib import Path

import jams
import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.features import compute_cqt, load_audio  # noqa: E402
from src.data.labels import jams_to_tab  # noqa: E402

AUDIO_DIRS = {"mic": ("audio_mono-mic", "_mic.wav")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs/preprocess.yaml"))
    p.add_argument("--raw", default=str(ROOT / "data/raw/guitarset"))
    p.add_argument("--out", default=str(ROOT / "data/processed"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    audio_dir, suffix = AUDIO_DIRS[cfg["audio"]["source"]]
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    track_ids = sorted(f.stem for f in (raw / "annotation").glob("*.jams"))[: args.limit]
    totals = {"notes": 0, "out_of_range": 0, "max_fret": 0}
    for tid in tqdm(track_ids):
        dst = out / f"{tid}.npz"
        if dst.exists() and not args.overwrite:
            continue
        y = load_audio(raw / audio_dir / f"{tid}{suffix}", sr)
        cqt = compute_cqt(y, sr, hop, cfg["cqt"]["n_bins"], cfg["cqt"]["bins_per_octave"])
        jam = jams.load(str(raw / "annotation" / f"{tid}.jams"))
        tab, onset, st = jams_to_tab(jam, len(cqt), sr, hop,
                                     num_frets=cfg["labels"]["num_frets"],
                                     open_strings=cfg["labels"]["open_strings_midi"])
        np.savez_compressed(dst, cqt=cqt, tab=tab, onset=onset)
        totals["notes"] += st["notes"]
        totals["out_of_range"] += st["out_of_range"]
        totals["max_fret"] = max(totals["max_fret"], st["max_fret"])
        if st["out_of_range"]:
            tqdm.write(f"{tid}: {st['out_of_range']} nota perde aralığı dışında (max {st['max_fret']})")

    print(f"Bitti. {len(track_ids)} kayıt, {totals['notes']} nota, "
          f"aralık dışı {totals['out_of_range']}, en yüksek perde {totals['max_fret']}")


if __name__ == "__main__":
    main()
