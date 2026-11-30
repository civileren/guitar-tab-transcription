"""Değerlendirme metrikleri.

Girdiler (frame, 6) int etiket matrisleridir: 0 = sessiz, k = perde k-1.

1) Frame seviyesi (TabCNN'in Metrics.py'si ile birebir aynı tanım, sonuçlar
   makaledeki tabloyla karşılaştırılabilir):
   - pitch P/R/F: her frame'de çalan perdelerin kümesi (aynı perde iki telde
     çalınsa bile bir kez sayılır).
   - tab P/R/F: her frame'de (tel, perde) çiftleri.
   - TDR (tablature disambiguation rate) = tab precision / pitch precision.
     Doğru bulunan perdelerin ne kadarının doğru telde/perdede olduğu.
   Metrikler test oyuncusunun bütün frame'leri birleştirilerek hesaplanır.

2) Nota seviyesi (mir_eval): frame'ler notalara çevrilir, onset toleransı
   50 ms, offset dikkate alınmaz.
"""
import mir_eval
import numpy as np

from src.data.labels import OPEN_STRINGS, tab_to_notes

N_PITCH = 128


def _pitch_roll(tab):
    """(T, 6) etiket -> (T, 128) bool perde matrisi."""
    T = tab.shape[0]
    roll = np.zeros((T, N_PITCH), dtype=bool)
    for s in range(6):
        on = tab[:, s] > 0
        roll[np.nonzero(on)[0], OPEN_STRINGS[s] + tab[on, s].astype(int) - 1] = True
    return roll


def _tab_roll(tab, n_classes=21):
    """(T, 6) etiket -> (T, 6, 20) bool (sessiz sınıfı hariç)."""
    onehot = np.eye(n_classes, dtype=bool)[tab.astype(int)]
    return onehot[..., 1:]


def _prf(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    npred, ngt = pred.sum(), gt.sum()
    p = tp / npred if npred else 0.0
    r = tp / ngt if ngt else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return float(p), float(r), float(f)


def frame_metrics(pred, gt):
    pp, pr, pf = _prf(_pitch_roll(pred), _pitch_roll(gt))
    tp, tr, tf = _prf(_tab_roll(pred), _tab_roll(gt))
    return {"pitch_p": pp, "pitch_r": pr, "pitch_f": pf,
            "tab_p": tp, "tab_r": tr, "tab_f": tf,
            "tdr": tp / pp if pp else 0.0}


def note_metrics(pred, gt, sr, hop_length, onset_tolerance=0.05):
    """mir_eval ile nota seviyesinde pitch ve tab P/R/F (offset yok)."""
    def notes(tab):
        iv, p, s, _ = tab_to_notes(tab, sr, hop_length)
        return iv, p, s

    r_iv, r_p, r_s = notes(gt)
    e_iv, e_p, e_s = notes(pred)
    out = {}
    for name, rp, ep in (("note_pitch", r_p, e_p),
                         ("note_tab", r_p + 100 * r_s, e_p + 100 * e_s)):
        if len(r_iv) == 0 or len(e_iv) == 0:
            out.update({f"{name}_p": 0.0, f"{name}_r": 0.0, f"{name}_f": 0.0})
            continue
        p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
            r_iv, mir_eval.util.midi_to_hz(rp), e_iv, mir_eval.util.midi_to_hz(ep),
            onset_tolerance=onset_tolerance, offset_ratio=None)
        out.update({f"{name}_p": p, f"{name}_r": r, f"{name}_f": f})
    return out
