"""Ses dosyası -> tab (uçtan uca çıkarım).

  1. ses yüklenir (tepe 1'e normalize, 22050 Hz), CQT hesaplanır (eğitimdekiyle aynı)
  2. her fold modeli olasılık üretir; olasılıklar ortalanır (6 modelin ensemble'ı)
  3. her tel için en olası sınıf seçilir, onset > 0.5
  4. frame'ler notalara çevrilir, çok kısa notalar (titreme) atılır

Uzun kayıtlar için CQT parçalara bölünür; her parçanın iki yanında bağlam
payı (margin) bırakılır ve sadece ortası kullanılır, böylece birleşim yerleri bozulmaz.
"""
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.features import compute_cqt, load_audio
from src.data.labels import tab_to_notes
from src.models.crnn import CRNN

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
SR, HOP = CFG["audio"]["sample_rate"], CFG["cqt"]["hop_length"]


def load_models(run_dir, device):
    """Bir eğitim çalışmasındaki bütün fold<k>.pt modellerini yükler."""
    import json
    run_dir = Path(run_dir)
    args = json.load(open(run_dir / "results.json"))["args"]
    models = []
    for ckpt in sorted(run_dir.glob("fold?.pt")):
        m = CRNN(use_rnn=not args["no_rnn"]).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models.append(m)
    if not models:
        raise FileNotFoundError(f"{run_dir} içinde fold?.pt yok")
    return models


@torch.no_grad()
def predict_probs(models, cqt, device, chunk=3000, margin=200):
    """cqt (T, 192) -> tab olasılıkları (T, 6, 21), onset olasılıkları (T, 6)."""
    x = torch.from_numpy(np.log1p(cqt)).float().to(device)
    T = len(x)
    tab_p = np.zeros((T, 6, 21), dtype=np.float32)
    on_p = np.zeros((T, 6), dtype=np.float32)
    for start in range(0, T, chunk):
        a, b = max(0, start - margin), min(T, start + chunk + margin)
        seg = x[a:b][None, None]
        tp, op = 0, 0
        for m in models:
            tab, onset = m(seg)
            tp = tp + tab[0].softmax(-1)
            op = op + torch.sigmoid(onset[0])
        keep = slice(start - a, start - a + min(chunk, T - start))
        tab_p[start:start + chunk] = (tp / len(models))[keep].cpu().numpy()
        on_p[start:start + chunk] = (op / len(models))[keep].cpu().numpy()
    return tab_p, on_p


def transcribe(audio_path, models, device, min_note=0.05):
    """Dönüş: dict(tab (T,6), onset (T,6), notes=(intervals, pitches, strings, frets), y)."""
    y = load_audio(audio_path, SR)
    c = CFG["cqt"]
    cqt = compute_cqt(y, SR, c["hop_length"], c["n_bins"], c["bins_per_octave"])
    tab_p, on_p = predict_probs(models, cqt, device)
    tab = tab_p.argmax(-1)
    onset = on_p > 0.5
    iv, p, s, f = tab_to_notes(tab, SR, HOP, onset=onset)
    keep = (iv[:, 1] - iv[:, 0]) >= min_note
    order = np.lexsort((s[keep], iv[keep, 0]))
    notes = tuple(a[keep][order] for a in (iv, p, s, f))
    return {"tab": tab, "onset": onset, "notes": notes, "y": y}
