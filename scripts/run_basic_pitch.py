"""Basic Pitch (Bittner et al., 2022) ile pitch-only baseline.

Basic Pitch tel/perde vermez, sadece nota (MIDI perde + zaman) verir. Bu yüzden
yalnızca pitch metrikleriyle karşılaştırılır.

DİKKAT: Basic Pitch'in eğitim verisinde GuitarSet de var. Yani GuitarSet
üzerinde ölçülen sonuç, Basic Pitch için iyimser bir sonuçtur (test
oyuncularını eğitimde duymuş olabilir). Raporda bunu belirtin.

Ayrı bir ortamda çalışır (basic-pitch Python 3.12'ye kurulmuyor):
  py -3.9 -m venv .venv-bp
  .venv-bp\Scripts\python -m pip install "basic-pitch[onnx]" mir_eval jams pyyaml
  .venv-bp\Scripts\python scripts/run_basic_pitch.py

Çıktı: results/basic_pitch.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import _pitch_roll, _prf, note_metrics_from_notes  # noqa: E402


def notes_to_roll(intervals, pitches, n_frames, sr, hop):
    roll = np.zeros((n_frames, 128), dtype=bool)
    t = np.arange(n_frames) * hop / sr
    for (on, off), p in zip(intervals, pitches):
        a, b = np.searchsorted(t, on), np.searchsorted(t, off)
        roll[a:b, int(p)] = True
    return roll


def main():
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict
    from src.data.labels import tab_to_notes

    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    raw, processed = ROOT / "data/raw/guitarset", ROOT / "data/processed"
    model = Model(ICASSP_2022_MODEL_PATH)

    per_player = {p: {"pred": [], "gt": [], "notes": []} for p in range(6)}
    ids = sorted(f.stem for f in processed.glob("*.npz"))
    for i, tid in enumerate(ids):
        _, _, events = predict(str(raw / "audio_mono-mic" / f"{tid}_mic.wav"), model)
        # events: (başlangıç, bitiş, midi, genlik, pitch bend)
        e_iv = np.array([[e[0], e[1]] for e in events]).reshape(-1, 2)
        e_p = np.array([e[2] for e in events], dtype=int)
        d = np.load(processed / f"{tid}.npz")
        gt = d["tab"]
        # onset ile referans notalar JAMS notalarıyla birebir aynı
        r_iv, r_p, _, _ = tab_to_notes(gt, sr, hop, onset=d["onset"])
        p = int(tid[:2])
        per_player[p]["pred"].append(notes_to_roll(e_iv, e_p, len(gt), sr, hop))
        per_player[p]["gt"].append(_pitch_roll(gt))
        per_player[p]["notes"].append(note_metrics_from_notes(r_iv, r_p, e_iv, e_p))
        if i % 30 == 0:
            print(f"{i + 1}/{len(ids)} {tid}", flush=True)

    folds = {}
    for p, d in per_player.items():
        pp, pr, pf = _prf(np.concatenate(d["pred"]), np.concatenate(d["gt"]))
        folds[f"player{p}"] = {"pitch_p": pp, "pitch_r": pr, "pitch_f": pf,
                               "note_pitch_f": float(np.mean([n["f"] for n in d["notes"]]))}
    keys = ["pitch_p", "pitch_r", "pitch_f", "note_pitch_f"]
    folds["mean"] = {k: float(np.mean([folds[f"player{p}"][k] for p in range(6)])) for k in keys}
    folds["std"] = {k: float(np.std([folds[f"player{p}"][k] for p in range(6)])) for k in keys}
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(folds, open(ROOT / "results/basic_pitch.json", "w"), indent=2)
    for k in keys:
        print(f"  {k:13s} {folds['mean'][k]:.3f} ± {folds['std'][k]:.3f}")


if __name__ == "__main__":
    main()
