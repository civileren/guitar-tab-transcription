"""Şarkıdan gitar sesini ayırır (isteğe bağlı ek; ana proje bunu kullanmaz).

Demucs'un 6 parçalı modeli (htdemucs_6s: vokal, davul, bas, gitar, piyano, diğer) ile
şarkıdaki gitarı ayırıp wav olarak yazar. Çıkan dosya normal akışla tab'a çevrilir:

  python scripts/separate_guitar.py sarki.mp3            # -> sarki.guitar.wav
  python scripts/transcribe.py sarki.guitar.wav          # ya da web demoya yükle

Kurulum (bir kere; ana .venv'e dokunmaz, paketler ayrı klasöre gider):
  .venv/Scripts/python.exe -m pip install --no-deps --target .venv-demucs demucs dora-search
      julius einops openunmix omegaconf antlr4-python3-runtime retrying treetable submitit cloudpickle
Model ağırlıkları ilk çalıştırmada indirilir (torch hub önbelleği).

Not: ayrılan gitar temiz değildir (başka enstrümanlardan sızıntı olur); tab kalitesi tek
gitar kaydına göre belirgin şekilde düşer. Model tek akustik gitarla eğitildi.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
DEMUCS_DIR = ROOT / ".venv-demucs"
SR = 44100           # Demucs'un çalıştığı örnekleme hızı


def load_stereo(path):
    """ffmpeg ile her biçimi 44.1 kHz stereo float'a çevirir -> (2, N)."""
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg gerekli")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2",
                          "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


_MODEL = None


def get_demucs(device):
    global _MODEL
    if _MODEL is None:
        if not DEMUCS_DIR.exists():
            raise SystemExit(f"{DEMUCS_DIR} yok; kurulum için bu dosyanın başındaki komuta bakın")
        sys.path.insert(0, str(DEMUCS_DIR))
        from demucs.pretrained import get_model
        _MODEL = get_model("htdemucs_6s").to(device).eval()
    return _MODEL


def separate_array(y, device, progress=False):
    """y: (2, N) 44.1 kHz -> {parça adı: (2, N) dizi}."""
    model = get_demucs(device)            # önce: .venv-demucs yolunu ekler
    from demucs.apply import apply_model
    y = torch.as_tensor(y, dtype=torch.float32)
    ref = y.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(model, ((y - mu) / sd)[None].to(device), device=device,
                          shifts=1, split=True, overlap=0.25, progress=progress)[0]
    out = out * sd + mu
    return {name: out[i].cpu().numpy() for i, name in enumerate(model.sources)}


def separate(path, device):
    """Dönüş: {parça adı: (2, N) dizi}."""
    get_demucs(device)
    return separate_array(load_stereo(path), device, progress=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--out", default=None, help="varsayılan: <ad>.guitar.wav")
    ap.add_argument("--all", action="store_true", help="bütün parçaları da yaz")
    args = ap.parse_args()
    src = Path(args.audio)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stems = separate(src, device)
    out = Path(args.out) if args.out else src.with_name(src.stem + ".guitar.wav")
    sf.write(out, stems["guitar"].T, SR)
    print(f"gitar: {out}")
    if args.all:
        for name, a in stems.items():
            if name != "guitar":
                p = src.with_name(f"{src.stem}.{name}.wav")
                sf.write(p, a.T, SR)
                print(f"{name}: {p}")


if __name__ == "__main__":
    main()
