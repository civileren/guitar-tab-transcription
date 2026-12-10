"""Notalar -> MusicXML (MuseScore'da açılır) ve düz metin (ASCII) tab.

Notalar saniye cinsindendir; nota kâğıdı için ritme çevrilmeleri gerekir:
  - tempo (BPM) verilir ya da librosa ile tahmin edilir
  - başlangıç ve bitişler 16'lık ızgaraya yuvarlanır (4/4, ölçü = 16 birim)
  - aynı ızgara noktasında başlayan notalar akor olur; akor bir sonraki akora ya da
    en uzun notasının bitişine kadar sürer (tek ses / voice; arada boşluk varsa es)
  - ölçü çizgisini geçen değerler bölünüp bağ (tie) ile bağlanır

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


def quantize(notes, bpm):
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
    total = -(-t // MEASURE) * MEASURE if t else MEASURE
    if total > t:
        events.append((t, total - t, None))
    return events


def split_measures(events):
    """Ölçü çizgisini geçen olayları böler. Dönüş: ölçü listesi, her biri
    [(süre, notalar, bağ_başlar, bağ_biter)]."""
    measures = {}
    for start, dur, notes in events:
        pos, first = start, True
        while dur > 0:
            m, off = divmod(pos, MEASURE)
            d = min(dur, MEASURE - off)
            dur -= d
            measures.setdefault(m, []).append(
                (d, notes, notes is not None and dur > 0, notes is not None and not first))
            pos += d
            first = False
    return [measures.get(m, [(MEASURE, None, False, False)]) for m in range(max(measures) + 1)]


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


def _attributes(tab, bpm):
    a = [f"<attributes><divisions>{UNITS_PER_BEAT}</divisions><key><fifths>0</fifths></key>"
         "<time><beats>4</beats><beat-type>4</beat-type></time>"]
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


def _part(measures, tab, bpm):
    out = []
    for i, meas in enumerate(measures, 1):
        x = [f'<measure number="{i}">']
        if i == 1:
            x.append(_attributes(tab, bpm))
        for d, notes, tie_start, tie_stop in meas:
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
        x.append("</measure>")
        out.append("".join(x))
    return "\n".join(out)


def to_musicxml(notes, bpm, title="Transcription"):
    measures = split_measures(quantize(notes, bpm))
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
            f'<part id="P1">\n{_part(measures, False, bpm)}\n</part>\n'
            f'<part id="P2">\n{_part(measures, True, bpm)}\n</part>\n'
            "</score-partwise>\n")


def to_ascii(notes, bpm, measures_per_line=4):
    """16'lık ızgarada düz metin tab. Her sütun bir 16'lık; perde 2 karakter."""
    events = quantize(notes, bpm)
    total = events[-1][0] + events[-1][1]
    grid = [["--"] * total for _ in range(6)]
    for start, _, ns in events:
        for _, s, f in ns or []:
            grid[s][start] = f"{f:<2d}".replace(" ", "-")
    names = ["E", "A", "D", "G", "B", "e"]
    lines = [f"Tempo ~{round(bpm)} BPM, 4/4, her sütun bir 16'lık"]
    step = measures_per_line * MEASURE
    for a in range(0, total, step):
        lines.append("")
        for s in range(5, -1, -1):   # ince Mi üstte
            row = "|".join("".join(grid[s][m:m + MEASURE])
                           for m in range(a, min(a + step, total), MEASURE))
            lines.append(f"{names[s]}|{row}|")
    return "\n".join(lines) + "\n"
