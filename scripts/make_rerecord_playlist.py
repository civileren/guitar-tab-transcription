"""Gerçek telefon testi için yeniden kayıt (re-recording) listesi hazırlar.

GuitarSet'ten her oyuncudan 2 parça (biri comp, biri solo; farklı tarzlar) seçer,
her birinden CLIP saniyelik bir bölüm alır ve tek bir ses dosyasında birleştirir.
Başta ve sonda 1 kHz senkron bip vardır; telefonla yeniden kaydedilen dosya bu
biplerle (ve çapraz korelasyonla) orijinale hizalanır. Doğru tab GuitarSet
etiketlerinden gelir; her parça, o oyuncuyu eğitimde görmemiş fold modeliyle
değerlendirilir.

Çıktı:
  data/phone_real/playlist.wav    hoparlörden çalınacak dosya (44.1 kHz)
  data/phone_real/playlist.mp3    aynı dosya, başka cihaza göndermek için
  data/phone_real/playlist.json   her parçanın kaynağı ve listedeki konumu

Kullanım:  python scripts/make_rerecord_playlist.py
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data/raw/guitarset/audio_mono-mic"
OUT = ROOT / "data/phone_real"
CLIP, CLIP_START, GAP, LEAD = 20.0, 2.0, 1.5, 3.0
BEEP_F, BEEP_LEN = 1000.0, 0.3
TARGET_RMS = 0.05
PAT = re.compile(r"(\d\d)_([A-Za-z]+)\d-\d+-[A-G][#b]?_(comp|solo)_mic$")


def beep(sr):
    t = np.arange(int(BEEP_LEN * sr)) / sr
    env = np.minimum(1, np.minimum(t, BEEP_LEN - t) / 0.005)   # 5 ms yumuşak kenar
    return 0.5 * np.sin(2 * np.pi * BEEP_F * t) * env


def pick():
    """Her oyuncu için bir comp ve bir solo; oyuncular arasında tarzları döndürür."""
    files = sorted(AUDIO.glob("*_mic.wav"))
    genres = ["BN", "Funk", "Jazz", "Rock", "SS"]
    chosen = []
    for p in range(6):
        for j, style in enumerate(["comp", "solo"]):
            g = genres[(2 * p + j) % len(genres)]
            cands = [f for f in files
                     if (m := PAT.match(f.stem)) and m.group(1) == f"{p:02d}"
                     and m.group(2) == g and m.group(3) == style
                     and sf.info(f).duration >= CLIP_START + CLIP]
            chosen.append(cands[0])
    return chosen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clips = pick()
    sr = sf.info(clips[0]).samplerate
    parts = [np.zeros(int(1.0 * sr)), beep(sr), np.zeros(int(LEAD * sr))]
    pos = sum(len(x) for x in parts)
    manifest = {"sr": sr, "beep_start": 1.0, "clips": []}
    for f in clips:
        y, fsr = sf.read(f, dtype="float32")
        assert fsr == sr
        seg = y[int(CLIP_START * sr): int((CLIP_START + CLIP) * sr)]
        seg = seg * (TARGET_RMS / (np.sqrt(np.mean(seg ** 2)) + 1e-9))
        fade = int(0.02 * sr)
        seg[:fade] *= np.linspace(0, 1, fade)
        seg[-fade:] *= np.linspace(1, 0, fade)
        manifest["clips"].append({"track": f.stem.removesuffix("_mic"),
                                  "player": int(f.stem[:2]),
                                  "src_start": CLIP_START, "dur": CLIP,
                                  "playlist_start": pos / sr})
        parts += [seg, np.zeros(int(GAP * sr))]
        pos += len(seg) + int(GAP * sr)
    manifest["beep_end"] = pos / sr
    parts += [beep(sr), np.zeros(int(2.0 * sr))]
    y = np.concatenate(parts)
    y = 0.9 * y / np.abs(y).max()
    sf.write(OUT / "playlist.wav", y, sr, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "playlist.wav"),
                    "-b:a", "192k", str(OUT / "playlist.mp3")], check=True)
    (OUT / "playlist.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for c in manifest["clips"]:
        print(f"{c['playlist_start']:6.1f} sn  {c['track']}")
    print(f"toplam {len(y) / sr / 60:.1f} dk")


if __name__ == "__main__":
    main()
