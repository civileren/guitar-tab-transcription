"""JAMS anotasyonu <-> frame başına tablatür etiketi.

Etiket formatı: (frame sayısı, 6) int8 matris.
  0      = tel sessiz
  k > 0  = perde k-1 (yani 1 -> açık tel, 20 -> perde 19)
Tel sırası: 0 = kalın E (MIDI 40) ... 5 = ince E (MIDI 64).

Frame t'nin etiketi, t * hop / sr anında o telde çalan notaya bakılarak
belirlenir. TabCNN da aynı şekilde yapar (jams.Annotation.to_samples).

TabCNN'den bilinçli bir fark: TabCNN'de perde 19 yanlışlıkla sessiz sayılır
(correct_numbering içinde n+1 > 19 kontrolü). Biz perde 0–19'un hepsini
tutuyoruz. GuitarSet'te perde 19 çok nadir olduğu için sonuca etkisi ihmal
edilebilir; raporda belirtmek yeterli.
"""
import numpy as np

OPEN_STRINGS = (40, 45, 50, 55, 59, 64)


def jams_to_tab(jam, n_frames, sr, hop_length, num_frets=20,
                open_strings=OPEN_STRINGS):
    """JAMS -> (tab, onset, stats).

    tab:    (n_frames, 6) int8, yukarıdaki format.
    onset:  (n_frames, 6) uint8, notanın başladığı frame'de 1.
    stats:  aralık dışı (perde < 0 veya >= num_frets) nota sayısı.
    """
    tab = np.zeros((n_frames, 6), dtype=np.int8)
    onset = np.zeros((n_frames, 6), dtype=np.uint8)
    frame_times = np.arange(n_frames) * hop_length / sr
    stats = {"notes": 0, "out_of_range": 0, "max_fret": 0}

    anns = jam.search(namespace="note_midi")
    if len(anns) != 6:
        raise ValueError(f"6 tel bekleniyordu, {len(anns)} note_midi anotasyonu var")

    for s, ann in enumerate(anns):
        for note in ann.data:
            fret = int(round(note.value)) - open_strings[s]
            stats["notes"] += 1
            stats["max_fret"] = max(stats["max_fret"], fret)
            if fret < 0 or fret >= num_frets:
                stats["out_of_range"] += 1
                continue
            # note.time <= t < note.time + duration olan frame'ler
            start = np.searchsorted(frame_times, note.time, side="left")
            end = np.searchsorted(frame_times, note.time + note.duration, side="left")
            if end <= start:
                # nota iki frame arasına düşecek kadar kısa: en yakın frame'e yaz
                start = min(int(round(note.time * sr / hop_length)), n_frames - 1)
                end = start + 1
            tab[start:end, s] = fret + 1
            onset[start, s] = 1
    return tab, onset, stats


def tab_to_notes(tab, sr, hop_length, open_strings=OPEN_STRINGS, onset=None):
    """Etiket matrisini notalara çevirir (değerlendirme ve kontrol için).

    Aynı teldeki ardışık aynı perde frame'leri tek nota sayılır. onset
    verilirse, aynı perde devam ederken gelen yeni onset notayı böler.

    Dönüş: intervals (N, 2) saniye, pitches (N,) MIDI, strings (N,), frets (N,)
    """
    frame_dur = hop_length / sr
    intervals, pitches, strings, frets = [], [], [], []
    n_frames = tab.shape[0]
    for s in range(tab.shape[1]):
        col = tab[:, s]
        t = 0
        while t < n_frames:
            v = col[t]
            if v == 0:
                t += 1
                continue
            e = t + 1
            while e < n_frames and col[e] == v and not (onset is not None and onset[e, s]):
                e += 1
            intervals.append((t * frame_dur, e * frame_dur))
            pitches.append(open_strings[s] + int(v) - 1)
            strings.append(s)
            frets.append(int(v) - 1)
            t = e
    return (np.array(intervals, dtype=float).reshape(-1, 2), np.array(pitches),
            np.array(strings), np.array(frets))
