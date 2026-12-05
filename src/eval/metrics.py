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


def note_metrics_from_notes(ref_iv, ref_pitch, est_iv, est_pitch, onset_tolerance=0.05):
    """Hazır nota listeleri için mir_eval P/R/F (offset yok). Perdeler MIDI."""
    if len(ref_iv) == 0 or len(est_iv) == 0:
        return {"p": 0.0, "r": 0.0, "f": 0.0}
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_iv, mir_eval.util.midi_to_hz(np.asarray(ref_pitch, float)),
        est_iv, mir_eval.util.midi_to_hz(np.asarray(est_pitch, float)),
        onset_tolerance=onset_tolerance, offset_ratio=None)
    return {"p": p, "r": r, "f": f}


def note_metrics(pred, gt, sr, hop_length, pred_onset=None, gt_onset=None,
                 onset_tolerance=0.05):
    """mir_eval ile nota seviyesinde pitch ve tab P/R/F (offset yok).

    Onset matrisleri verilirse, aynı perde devam ederken gelen yeni onset notayı
    böler (tekrarlanan notalar). gt_onset ile referans JAMS notalarıyla birebir
    aynıdır (scripts/check_labels.py bunu doğrular).
    """
    r_iv, r_p, r_s, _ = tab_to_notes(gt, sr, hop_length, onset=gt_onset)
    e_iv, e_p, e_s, _ = tab_to_notes(pred, sr, hop_length, onset=pred_onset)
    out = {}
    for name, rp, ep in (("note_pitch", r_p, e_p),
                         ("note_tab", r_p + 100 * r_s, e_p + 100 * e_s)):
        m = note_metrics_from_notes(r_iv, rp, e_iv, ep, onset_tolerance)
        out.update({f"{name}_p": m["p"], f"{name}_r": m["r"], f"{name}_f": m["f"]})
    return out
