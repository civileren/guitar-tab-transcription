"""Uçtan uca: gitar kaydı -> tab (MusicXML + düz metin).

Kullanım:
  python scripts/transcribe.py kayit.wav
  python scripts/transcribe.py kayit.wav --bpm 120 --out cikti/kayit
  python scripts/transcribe.py kayit.wav --model runs/crnn_play5_aug/<zaman>

Çıktı (varsayılan: ses dosyasının yanına):
  <ad>.musicxml   MuseScore ile açılır (nota + tab)
  <ad>.tab.txt    düz metin tab

Varsayılan model: models/crnn_play5_aug (repoda; CRNN + playability loss +
augmentation, 6 fold modelinin ortalaması). Yoksa runs/crnn_play5_aug altındaki en yeni çalışma.
Not: GuitarSet kayıtlarının her biri bu 6 modelden 5'inin eğitiminde kullanıldı; GuitarSet
üzerindeki çıktılar sadece gösterim içindir, ölçüm için results/ altındaki fold sonuçlarına bakın.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.export.tab_export import detect_beats, estimate_bpm, to_ascii, to_musicxml  # noqa: E402
from src.transcribe import SR, load_models, transcribe  # noqa: E402


def default_model():
    if (ROOT / "models/crnn_play5_aug/results.json").exists():   # repoda paylaşılan model
        return ROOT / "models/crnn_play5_aug"
    runs = sorted((ROOT / "runs/crnn_play5_aug").glob("*/results.json"))
    if not runs:
        sys.exit("Model bulunamadı. Önce eğitin: python scripts/train_crnn.py "
                 "--aug 0.5 --play-weight 5 --name crnn_play5_aug  (ya da --model verin)")
    return runs[-1].parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default=None, help="eğitim çalışması klasörü (fold?.pt içerir)")
    ap.add_argument("--bpm", type=float, default=None, help="verilmezse tahmin edilir")
    ap.add_argument("--out", default=None, help="çıktı yolu, uzantısız")
    ap.add_argument("--beats", choices=["auto", "3", "4"], default="auto",
                    help="ölçü: auto = tahmin, 4 = 4/4, 3 = 3/4")
    ap.add_argument("--detailed", action="store_true",
                    help="ayrıntılı 16'lık ritim (varsayılan: sade 8'lik ritim + akor adları)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = Path(args.model) if args.model else default_model()
    t0 = time.time()
    models = load_models(model_dir, device)
    r = transcribe(args.audio, models, device)
    bpm = args.bpm or estimate_bpm(r["y"], SR)
    beats = int(args.beats) if args.beats != "auto" else detect_beats(r["notes"], bpm)
    out = Path(args.out) if args.out else Path(args.audio).with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    title = Path(args.audio).stem
    Path(f"{out}.musicxml").write_text(to_musicxml(r["notes"], bpm, title, simple=not args.detailed, beats=beats), encoding="utf-8")
    Path(f"{out}.tab.txt").write_text(to_ascii(r["notes"], bpm, simple=not args.detailed, beats=beats), encoding="utf-8")
    print(f"model: {model_dir} ({len(models)} fold) | {len(r['notes'][0])} nota | "
          f"tempo {bpm:.0f} BPM | ölçü {beats}/4 | {time.time() - t0:.1f} sn")
    print(f"yazıldı: {out}.musicxml, {out}.tab.txt")


if __name__ == "__main__":
    main()
