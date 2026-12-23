"""Notalar -> MusicXML (MuseScore'da açılır) ve düz metin (ASCII) tab.

Notalar saniye cinsindendir; nota kâğıdı için ritme çevrilmeleri gerekir:
  - tempo (BPM) verilir ya da librosa ile tahmin edilir
  - başlangıç ve bitişler 16'lık ızgaraya yuvarlanır (4/4, ölçü = 16 birim)
  - aynı ızgara noktasında başlayan notalar akor olur; akor bir sonraki akora ya da
    en uzun notasının bitişine kadar sürer (tek ses / voice; arada boşluk varsa es)
  - ölçü çizgisini geçen değerler bölünüp bağ (tie) ile bağlanır

Varsayılan "sade" yazım (simple=True) gitaristin okuyacağı biçimdir: tempo 70–140 aralığına
katlanır, başlangıçlar 8'lik ızgaraya yuvarlanır, bir dörtlükten kısa boşluklar es yerine
önceki akorun uzaması olarak yazılır ve yarım ölçü başına akor adı (majör/minör) eklenir.
Akor adı doğruluğu GuitarSet comp kayıtlarında, model çıktısıyla: pop/rock/şarkıcı-söz yazarı
%73–78, caz/bossa/funk %49–55 (doğru tablarla bile %65; karmaşık akorlar iki şablona sığmıyor).
simple=False eski ayrıntılı 16'lık yazımdır.
Ölçü varsayılan 4/4; beats=3 ile 3/4 yazılır.

MusicXML'de iki parça yazılır: 1) normal nota (sol anahtarı, 8vb, gitarın yazım
geleneği), 2) tab (6 çizgi, her notada tel ve perde). Tel numarası MusicXML'de
1 = ince Mi; bizde 0 = kalın Mi, bu yüzden string = 6 - s.
"""
from xml.sax.saxutils import escape

import numpy as np

UNITS_PER_BEAT = 4                 # 16'lık
MEASURE = 4 * UNITS_PER_BEAT       # 4/4
# birim -> (MusicXML tipi, noktalı mı); bunların toplamı olarak yazılır
VALUES = [(16, "whole", False), (12, "half", True), (8, "half", False),
          (6, "quarter", True), (4, "quarter", False), (3, "eighth", True),
          (2, "eighth", False), (1, "16th", False)]
STEPS = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
ALTER = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
TUNING = [("E", 2), ("A", 2), ("D", 3), ("G", 3), ("B", 3), ("E", 4)]   # kalından inceye


def estimate_bpm(y, sr):
    import librosa
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(np.atleast_1d(tempo)[0])


def quantize(notes, bpm, measure=MEASURE):
    """Notalar -> olay listesi [(başlangıç, süre, [(perde, tel, perde_no), ...] veya None=es)]."""
    iv, pitches, strings, frets = notes
    unit = 60.0 / bpm / UNITS_PER_BEAT
    chords = {}
    for (on, off), p, s, f in zip(iv, pitches, strings, frets):
        q_on = int(round(on / unit))
        q_off = max(q_on + 1, int(round(off / unit)))
        c = chords.setdefault(q_on, {})
        if s not in c or q_off > c[s][3]:       # tel başına bir nota (en uzunu)
            c[s] = (int(p), int(s), int(f), q_off)
    starts = sorted(chords)
    events, t = [], 0
    for i, q in enumerate(starts):
        if q > t:
            events.append((t, q - t, None))
        end = max(n[3] for n in chords[q].values())
        if i + 1 < len(starts):
            end = min(end, starts[i + 1])
        notes_q = sorted(((n[0], n[1], n[2]) for n in chords[q].values()), key=lambda n: n[1])
        events.append((q, end - q, notes_q))
        t = end
    total = -(-t // measure) * measure if t else measure
    if total > t:
        events.append((t, total - t, None))
    return events


GRID = 2          # sade ritim: 8'lik ızgara
REST_MIN = 4      # sade ritim: bir dörtlükten kısa boşluklar es yazılmaz, önceki akor uzar


def fold_bpm(bpm):
    """Tempo tahmini sık sık iki katı / yarısı çıkar; okunur aralığa (70–140) katlar."""
    while bpm > 140:
        bpm /= 2
    while bpm < 70:
        bpm *= 2
    return bpm


def quantize_simple(notes, bpm, measure=MEASURE, align=True):
    """Gitaristin okuyacağı sade ritim (quantize ile aynı çıktı biçimi).

    - başlangıçlar 8'lik ızgaraya yuvarlanır, aynı noktadakiler akor olur
    - akor bir sonraki akora kadar uzar; araya giren boşluk bir dörtlükten kısaysa es yazılmaz
    - böylece 16'lık esler, noktalı değerler ve bağlar büyük ölçüde kaybolur
    - ölçü çizgileri, kalın tellerdeki (bas) notalar ölçü başına en çok denk gelecek şekilde
      kaydırılır (baştaki boşluk es olur); ilk nota her zaman ölçü başı değildir
    Notaların perdesi ve teli değişmez, sadece yazılışı sadeleşir.
    """
    iv, pitches, strings, frets = notes
    unit = 60.0 / bpm / UNITS_PER_BEAT
    chords = {}
    for (on, off), p, s, f in zip(iv, pitches, strings, frets):
        q_on = int(round(on / unit / GRID)) * GRID
        c = chords.setdefault(q_on, {})
        if s not in c or off > c[s][3]:
            c[s] = (int(p), int(s), int(f), off / unit)
    starts = sorted(chords)
    events, t = [], 0
    for i, q in enumerate(starts):
        if q > t:
            events.append((t, q - t, None))
        own = max(q + GRID, int(np.ceil(max(n[3] for n in chords[q].values()) / GRID)) * GRID)
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        end = own if nxt is None else (nxt if nxt - own < REST_MIN else min(own, nxt))
        notes_q = sorted(((n[0], n[1], n[2]) for n in chords[q].values()), key=lambda n: n[1])
        events.append((q, end - q, notes_q))
        t = end
    # ölçü başı kaydırması: bas notası (E/A teli) ölçü başına en çok düşen kayma
    def score(off):
        return sum(1 + (n[0][1] <= 1) for q, _, n in events
                   if n is not None and (q + off) % measure == 0)
    off = max(range(0, measure, GRID), key=lambda o: (score(o), -o)) if align else 0
    if off:
        events = [(0, off, None)] + [(q + off, d, n) for q, d, n in events]
        t += off
    total = -(-t // measure) * measure if t else measure
    if total > t:
        events.append((t, total - t, None))
    return events


METER_MARGIN = 0.4   # 3/4 demek için gereken fark (GuitarSet'te 4/4 kayıtların %97'si 4/4 kalır)


def _autocorr(x, lag):
    x = x - x.mean()
    if len(x) <= lag:
        return 0.0
    return float((x[:-lag] * x[lag:]).sum() / ((x * x).sum() + 1e-9))


def detect_beats(notes, bpm):
    """Ölçü türü tahmini: 3 (3/4) ya da 4 (4/4).

    8'lik ızgarada iki dizi kurulur: vurgu (bas teli ve akor kalınlığı) ve akor değişimi
    (ardışık perde sınıfı dağılımlarının farkı). İkisi de ölçü başlarında artar; 3/4'te 6 ve
    12, 4/4'te 8 ve 16 sekizlik aralıkla tekrar eder. 3/4 ancak açık farkla öndeyse seçilir:
    GuitarSet'in 360 (hepsi 4/4) kaydında model çıktısıyla %97 doğru 4/4; denenen 11 gerçek
    kayıttan tek 3/4 olanı (Unutmak İstiyorum) doğru buldu. Emin değilse 4/4 döner.
    """
    if len(notes[0]) < 8:
        return 4
    ev = quantize_simple(notes, fold_bpm(bpm), measure=48, align=False)
    n = (ev[-1][0] + ev[-1][1]) // GRID
    accent, chroma = np.zeros(n), np.zeros((n, 12))
    for st, d, ns in ev:
        if ns is None:
            continue
        i = st // GRID
        accent[i] += 1 + (min(x[1] for x in ns) <= 1) + 0.3 * len(ns)
        for p, _, _ in ns:
            chroma[i:i + d // GRID, p % 12] += 1
    c = chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)
    change = np.r_[0, 1 - (c[1:] * c[:-1]).sum(1)]
    s3 = sum(_autocorr(x, lag) for x in (accent, change) for lag in (6, 12))
    s4 = sum(_autocorr(x, lag) for x in (accent, change) for lag in (8, 16))
    return 3 if s3 > s4 + METER_MARGIN else 4


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_TEMPLATES = {"maj": (0, 4, 7), "min": (0, 3, 7)}


def chord_labels(events, span=MEASURE // 2):
    """Her `span` birim (4/4'te yarım ölçü, 3/4'te bir ölçü) için akor adı (majör / minör).

    Perde sınıfları süreyle ağırlıklandırılır, en pes nota ek ağırlık alır; şablon dışında
    kalan notalar cezalandırılır. Yeterince net değilse ad yazılmaz. Ad sadece değiştiğinde
    döner. Dönüş: {olay başlangıcı: (kök 0-11, "maj"/"min")}.
    """
    total = events[-1][0] + events[-1][1]
    labels, last = {}, None
    for a in range(0, total, span):
        w = np.zeros(12)
        first = None
        for start, dur, ns in events:
            if ns is None:
                continue
            ov = min(start + dur, a + span) - max(start, a)
            if ov <= 0:
                continue
            if first is None and a <= start < a + span:
                first = start
            for p, _, _ in ns:
                w[p % 12] += ov
            w[min(n[0] for n in ns) % 12] += 0.5 * ov       # bas notası
        if first is None or w.sum() == 0:
            continue
        w = w / w.sum()
        best, score = None, 0.0
        for root in range(12):
            for kind, iv in _TEMPLATES.items():
                inside = sum(w[(root + i) % 12] for i in iv)
                sc = inside - (1 - inside) + 0.3 * w[root]
                if w[root] > 0.1 and w[(root + iv[1]) % 12] + w[(root + 7) % 12] > 0.1 and sc > score:
                    best, score = (root, kind), sc
        if best and score > 0.4 and best != last:
            labels[first] = best
            last = best
    return labels


def chord_name(label):
    root, kind = label
    return NOTE_NAMES[root] + ("m" if kind == "min" else "")


def split_measures(events, measure=MEASURE):
    """Ölçü çizgisini geçen olayları böler. Dönüş: ölçü listesi, her biri
    [(süre, notalar, bağ_başlar, bağ_biter)]."""
    measures = {}
    for start, dur, notes in events:
        pos, first = start, True
        while dur > 0:
            m, off = divmod(pos, measure)
            d = min(dur, measure - off)
            dur -= d
            measures.setdefault(m, []).append(
                (d, notes, notes is not None and dur > 0, notes is not None and not first))
            pos += d
            first = False
    return [measures.get(m, [(measure, None, False, False)]) for m in range(max(measures) + 1)]


def decompose(d):
    """Birim süreyi yazılabilir değerlere böler (ör. 5 -> 4 + 1)."""
    out = []
    for units, typ, dot in VALUES:
        while d >= units:
            out.append((units, typ, dot))
            d -= units
    return out


def _note_xml(pitch, string, fret, units, typ, dot, chord, tie_start, tie_stop, tab, staff_voice=1):
    step, alter, octave = STEPS[pitch % 12], ALTER[pitch % 12], pitch // 12 - 1
    x = ["<note>"]
    if chord:
        x.append("<chord/>")
    x.append(f"<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "")
             + f"<octave>{octave}</octave></pitch>")
    x.append(f"<duration>{units}</duration>")
    if tie_stop:
        x.append('<tie type="stop"/>')
    if tie_start:
        x.append('<tie type="start"/>')
    x.append(f"<voice>{staff_voice}</voice><type>{typ}</type>" + ("<dot/>" if dot else ""))
    if not tab and alter:
        x.append("<accidental>sharp</accidental>")
    if tab:
        x.append("<stem>none</stem>")
    nots = []
    if tie_stop:
        nots.append('<tied type="stop"/>')
    if tie_start:
        nots.append('<tied type="start"/>')
    if tab:
        nots.append(f"<technical><string>{6 - string}</string><fret>{fret}</fret></technical>")
    if nots:
        x.append("<notations>" + "".join(nots) + "</notations>")
    x.append("</note>")
    return "".join(x)


def _attributes(tab, bpm, beats=4):
    a = [f"<attributes><divisions>{UNITS_PER_BEAT}</divisions><key><fifths>0</fifths></key>"
         f"<time><beats>{beats}</beats><beat-type>4</beat-type></time>"]
    if tab:
        a.append('<clef><sign>TAB</sign><line>5</line></clef><staff-details><staff-lines>6</staff-lines>')
        for i, (step, octv) in enumerate(TUNING, 1):
            a.append(f'<staff-tuning line="{i}"><tuning-step>{step}</tuning-step>'
                     f"<tuning-octave>{octv}</tuning-octave></staff-tuning>")
        a.append("</staff-details>")
    else:
        a.append("<clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef>")
    a.append("</attributes>")
    if not tab:
        a.append('<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
                 f"<per-minute>{round(bpm)}</per-minute></metronome></direction-type>"
                 f'<sound tempo="{round(bpm)}"/></direction>')
    return "".join(a)


def _harmony_xml(label, alphatab=False):
    root, kind = label
    step, alter = STEPS[root], ALTER[root]
    if alphatab:
        # alphaTab 1.3 root-alter'i okuyamıyor (diyez düşüyor); adı kind@text ile hazır veriyoruz
        text = ("#" if alter else "") + ("m" if kind == "min" else "")
        return (f"<harmony><root><root-step>{step}</root-step></root>"
                f'<kind text="{text}">' + ("minor" if kind == "min" else "major") + "</kind></harmony>")
    return ("<harmony><root><root-step>" + step + "</root-step>"
            + (f"<root-alter>{alter}</root-alter>" if alter else "")
            + "</root><kind>" + ("minor" if kind == "min" else "major") + "</kind></harmony>")


def _part(measures, tab, bpm, labels=None, alphatab=False, beats=4):
    out = []
    for i, meas in enumerate(measures, 1):
        x = [f'<measure number="{i}">']
        if i == 1:
            x.append(_attributes(tab, bpm, beats))
        pos = (i - 1) * beats * UNITS_PER_BEAT
        for d, notes, tie_start, tie_stop in meas:
            if labels and not tie_stop and pos in labels:
                x.append(_harmony_xml(labels[pos], alphatab))
            parts = decompose(d)
            for j, (units, typ, dot) in enumerate(parts):
                if notes is None:
                    x.append(f"<note><rest/><duration>{units}</duration><voice>1</voice>"
                             f"<type>{typ}</type>" + ("<dot/>" if dot else "") + "</note>")
                    continue
                ts = tie_start or j < len(parts) - 1
                tp = tie_stop or j > 0
                for k, (p, s, f) in enumerate(notes):
                    x.append(_note_xml(p, s, f, units, typ, dot, k > 0, ts, tp, tab))
            pos += d
        x.append("</measure>")
        out.append("".join(x))
    return "\n".join(out)


def prepare(notes, bpm, simple=True, beats=4):
    """(olaylar, kullanılan tempo, akor adları). simple=False eski ayrıntılı (16'lık) yazım.
    beats: ölçüdeki dörtlük sayısı (4 = 4/4, 3 = 3/4)."""
    measure = beats * UNITS_PER_BEAT
    if not simple:
        return quantize(notes, bpm, measure), bpm, {}
    bpm = fold_bpm(bpm)
    events = quantize_simple(notes, bpm, measure)
    return events, bpm, chord_labels(events, span=measure // 2 if beats % 2 == 0 else measure)


def to_musicxml(notes, bpm, title="Transcription", simple=True, alphatab=False, beats=4):
    """alphatab=True: demodaki alphaTab çizimi için (akor adlarında diyez düzeltmesi)."""
    events, bpm, labels = prepare(notes, bpm, simple, beats)
    measures = split_measures(events, beats * UNITS_PER_BEAT)
    t = escape(title)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n'
            '<score-partwise version="4.0">'
            f"<work><work-title>{t}</work-title></work>"
            "<part-list>"
            '<score-part id="P1"><part-name>Gitar</part-name></score-part>'
            '<score-part id="P2"><part-name>Tab</part-name></score-part>'
            "</part-list>\n"
            f'<part id="P1">\n{_part(measures, False, bpm, labels, alphatab, beats)}\n</part>\n'
            f'<part id="P2">\n{_part(measures, True, bpm, labels, alphatab, beats)}\n</part>\n'
            "</score-partwise>\n")


def to_ascii(notes, bpm, measures_per_line=4, simple=True, beats=4):
    """Düz metin tab. Ayrıntılı: her sütun bir 16'lık. Sade: her sütun bir 8'lik ve
    tabın üstünde akor adları."""
    events, bpm, labels = prepare(notes, bpm, simple, beats)
    res = GRID if simple else 1                     # bir sütun kaç birim
    total = (events[-1][0] + events[-1][1]) // res
    grid = [["--"] * total for _ in range(6)]
    for start, _, ns in events:
        for _, s, f in ns or []:
            grid[s][start // res] = f"{f:<2d}".replace(" ", "-")
    names = ["E", "A", "D", "G", "B", "e"]
    col = "8'lik" if simple else "16'lık"
    lines = [f"Tempo ~{round(bpm)} BPM, {beats}/4, her sütun bir {col}"]
    per_m = beats * UNITS_PER_BEAT // res
    step = measures_per_line * per_m
    for a in range(0, total, step):
        lines.append("")
        if labels:
            row = [" "] * (2 + (2 * per_m + 1) * min(measures_per_line, -(-(total - a) // per_m)))
            for st, lab in labels.items():
                c = st // res
                if a <= c < a + step:
                    x = 2 + (c - a) * 2 + (c - a) // per_m
                    name = chord_name(lab)
                    row[x:x + len(name)] = list(name)
            lines.append("".join(row).rstrip())
        for s in range(5, -1, -1):   # ince Mi üstte
            row = "|".join("".join(grid[s][m:m + per_m])
                           for m in range(a, min(a + step, total), per_m))
            lines.append(f"{names[s]}|{row}|")
    return "\n".join(lines) + "\n"
