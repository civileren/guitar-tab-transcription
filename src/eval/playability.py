"""Çalınabilirlik ölçüleri (proposal, "New measure of quality").

Girdi (T, 6) tab etiketi: 0 = sessiz, k = perde k-1. Açık teller (perde 0) el
pozisyonunu etkilemediği için hesaba katılmaz; sadece basılı perdeler (>= 1) sayılır.

- span_ok: en az iki basılı perde olan frame'lerden, en yüksek ile en düşük perde
  arasındaki farkın MAX_SPAN'i aşmadığı frame'lerin oranı. MAX_SPAN = 4, yani bir el
  5 perdeyi kapsar (ör. 1–5). GuitarSet'teki insan tablarının %99.3'ü bu sınırın içinde.
- move_per_sec: el pozisyonunun (basılı en düşük perde, işaret parmağı) saniyede
  ortalama kaç perde kaydığı. Basılı perde olmayan frame'lerde el yerinde kalır.
"""
import numpy as np

MAX_SPAN = 4


def fretted(tab):
    """(T, 6) etiket -> (T, 6) float, basılı perde ya da NaN."""
    tab = np.asarray(tab, dtype=int)
    return np.where(tab >= 2, tab - 1, np.nan).astype(float)


def playability(tab, sr, hop_length, max_span=MAX_SPAN):
    fr = fretted(tab)
    n = np.sum(~np.isnan(fr), axis=1)
    chord = n >= 2
    if chord.any():
        span = np.nanmax(fr[chord], axis=1) - np.nanmin(fr[chord], axis=1)
        span_ok = float(np.mean(span <= max_span))
    else:
        span_ok = 1.0
    pos = np.full(len(fr), np.nan)
    pos[n > 0] = np.nanmin(fr[n > 0], axis=1)
    pos = pos[~np.isnan(pos)]
    move = float(np.abs(np.diff(pos)).sum()) if len(pos) > 1 else 0.0
    seconds = len(tab) * hop_length / sr
    return {"span_ok": span_ok, "move_per_sec": move / seconds}
