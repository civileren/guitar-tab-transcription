"""Web demo: gitar kaydı yükle -> tabı gör, dinle, indir.

Çalıştırma:
  python demo/app.py            # http://127.0.0.1:7860
Sadece bu bilgisayardan erişilir (127.0.0.1).

Sunucu modeli bir kere yükler. Yüklenen dosya geçici bir klasöre yazılır, wav
değilse ffmpeg ile wav'a çevrilir (telefonların m4a kayıtları için), işlendikten
sonra silinir.
"""
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import soundfile as sf
import torch
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.export.tab_export import (GRID, UNITS_PER_BEAT, detect_beats, estimate_bpm, prepare,  # noqa: E402
                                   to_ascii, to_musicxml)
from src.transcribe import SR, load_models, transcribe  # noqa: E402
from transcribe import default_model  # noqa: E402

MAX_MB = 30
MAX_SECONDS = 300
SF_FORMATS = {f".{k.lower()}" for k in sf.available_formats()}

app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"))
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = default_model()
MODELS = load_models(MODEL_DIR, DEVICE)


def warmup():
    """librosa'nın CQT'si ilk çağrıda derlenir (~20 sn); bunu açılışta yapıp ilk kullanıcıyı
    bekletmemek için 2 saniyelik sessizlikle bir kere çalıştırılır."""
    import numpy as np
    from src.data.features import compute_cqt
    from src.transcribe import CFG, predict_probs
    c = CFG["cqt"]
    cqt = compute_cqt(np.zeros(2 * SR), SR, c["hop_length"], c["n_bins"], c["bins_per_octave"])
    predict_probs(MODELS, cqt, DEVICE)


def to_readable(path):
    """soundfile'ın okuyamadığı biçimleri (m4a, aac...) ffmpeg ile wav'a çevirir."""
    if path.suffix.lower() in SF_FORMATS:
        return path
    if not shutil.which("ffmpeg"):
        raise ValueError(f"{path.suffix} files need ffmpeg; upload wav, mp3, flac or ogg")
    out = path.with_suffix(".wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", str(out)],
                   check=True, timeout=120)
    return out


def score_clock(notes, bpm, simple, beats):
    """Kayıttaki saniyeyi nota kâğıdındaki yere çevirmek için (tempo, baştaki kaydırma).

    kâğıttaki dörtlük = saniye * tempo / 60 + kaydırma. Kaydırma, ölçü çizgilerini hizalamak
    için quantize_simple'ın başa eklediği es kadardır. Demodaki ok bununla ilerler.
    """
    events, bpm, _ = prepare(notes, bpm, simple, beats)
    first = next((start for start, _, ns in events if ns), None)
    if first is None:
        return bpm, 0.0
    grid = GRID if simple else 1
    unit = 60.0 / bpm / UNITS_PER_BEAT
    return bpm, (first - min(int(round(on / unit / grid)) * grid for on, _ in notes[0])) / UNITS_PER_BEAT


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/transcribe")
def api_transcribe():
    f = request.files.get("audio")
    if f is None or not f.filename:
        return jsonify(error="No file chosen"), 400
    bpm = request.form.get("bpm", type=float)
    simple = request.form.get("detailed") != "1"   # varsayılan: sade ritim + akor adları
    beats_req = request.form.get("beats", "auto")          # "auto", "3" ya da "4"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / ("upload" + Path(f.filename).suffix.lower())
        f.save(src)
        try:
            wav = to_readable(src)
            info = sf.info(str(wav))
            if info.duration > MAX_SECONDS:
                return jsonify(error=f"The recording is too long ({info.duration:.0f} s); the limit is {MAX_SECONDS} s"), 400
            t0 = time.time()
            r = transcribe(wav, MODELS, DEVICE)
        except Exception as e:   # bozuk/okunamayan dosya; ayrıntı sadece sunucu günlüğüne
            app.logger.warning("işlenemedi: %s: %s", f.filename, e)
            return jsonify(error="Could not read the file. It may be damaged or in an unsupported format "
                                 "(try wav, mp3, flac, ogg or m4a)."), 400
    if not bpm or not 30 <= bpm <= 300:
        bpm = estimate_bpm(r["y"], SR)
    beats = {"3": 3, "4": 4}.get(beats_req) or detect_beats(r["notes"], bpm)
    title = Path(f.filename).stem
    # metin tabın ilk satırı Türkçe (komut satırıyla ortak); sayfa İngilizce olduğu için değiştirilir
    text = to_ascii(r["notes"], bpm, simple=simple, beats=beats).split("\n", 1)[1]
    text = f"Each column is {'an eighth' if simple else 'a sixteenth'} note\n" + text
    score_bpm, offset = score_clock(r["notes"], bpm, simple, beats)
    return jsonify(
        title=title,
        bpm=round(score_bpm),
        score_bpm=score_bpm,
        score_offset=offset,
        beats=beats,
        beats_auto=beats_req not in ("3", "4"),
        n_notes=int(len(r["notes"][0])),
        seconds=round(time.time() - t0, 1),
        duration=round(len(r["y"]) / SR, 1),
        musicxml=to_musicxml(r["notes"], bpm, title, simple=simple, beats=beats),
        musicxml_view=to_musicxml(r["notes"], bpm, title, simple=simple, alphatab=True, beats=beats),
        ascii=text,
    )


if __name__ == "__main__":
    print(f"model: {MODEL_DIR} ({len(MODELS)} fold, {DEVICE}) | ısınma...", flush=True)
    warmup()
    print("hazır: http://127.0.0.1:7860", flush=True)
    app.run(host="127.0.0.1", port=7860, debug=False)
