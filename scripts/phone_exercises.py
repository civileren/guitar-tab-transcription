"""Gerçek telefon testi için çalınacak alıştırmalar ve doğru cevapları (ground truth).

Telefonla kaydedilen kliplerde doğru tab, çalınan alıştırmanın kendisidir: kayıttan
önce burada tanımlanır, çalan kişi metronomla bunu çalar. Kayıttaki başlangıç anı
ve küçük tempo sapmaları değerlendirme sırasında hizalanır.

Her alıştırma için docs/phone_test/ altına yazar:
  <ad>.txt       okunacak ASCII tab (sütun = sekizlik)
  <ad>.musicxml  MuseScore'da açıp dinlemek için
  <ad>.json      doğru cevap: her nota için başlangıç/bitiş (sn, ilk vuruş = 0),
                 tel (0 = kalın Mi), perde, MIDI perdesi

Kullanım:  python scripts/phone_exercises.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.export.tab_export import to_musicxml  # noqa: E402

OPEN = [40, 45, 50, 55, 59, 64]   # kalın Mi -> ince Mi
OUT = ROOT / "docs" / "phone_test"

# Akor şekilleri: (tel, perde), tel 0 = kalın Mi
G = [(0, 3), (1, 2), (2, 0), (3, 0), (4, 0), (5, 3)]
C = [(1, 3), (2, 2), (3, 0), (4, 1), (5, 0)]
D = [(2, 0), (3, 2), (4, 3), (5, 2)]
EM = [(0, 0), (1, 2), (2, 2), (3, 0), (4, 0), (5, 0)]


def akorlar():
    """Her akora 1. vuruşta bir kez aşağı vur, 4 vuruş çınlasın."""
    ev = []
    for i, ch in enumerate([G, C, D, EM] * 2):
        ev.append((4 * i, 4, ch))
    return ev


def gam():
    """Do majör gam, 1. pozisyon, çeyrekler; çıkış ve iniş."""
    up = [(1, 3), (2, 0), (2, 2), (2, 3), (3, 0), (3, 2), (4, 0), (4, 1)]
    seq = up + up[-2::-1]
    return [(i, 2 if i == len(seq) - 1 else 1, [n]) for i, n in enumerate(seq)]


def pentatonik():
    """La minör pentatonik, 5. pozisyon, çeyrekler; çıkış ve iniş."""
    up = [(0, 5), (0, 8), (1, 5), (1, 7), (2, 5), (2, 7),
          (3, 5), (3, 7), (4, 5), (4, 8), (5, 5), (5, 8)]
    seq = up + up[-2::-1]
    return [(i, 2 if i == len(seq) - 1 else 1, [n]) for i, n in enumerate(seq)]


def arpej():
    """Parmakla arpej, sekizlikler; notalar ölçü sonuna kadar çınlar."""
    pats = [
        [(1, 0), (2, 2), (3, 2), (4, 1), (5, 0), (4, 1), (3, 2), (2, 2)],   # Am
        [(1, 3), (2, 2), (3, 0), (4, 1), (5, 0), (4, 1), (3, 0), (2, 2)],   # C
        [(0, 3), (2, 0), (3, 0), (4, 0), (5, 3), (4, 0), (3, 0), (2, 0)],   # G
        [(0, 0), (2, 2), (3, 0), (4, 0), (5, 0), (4, 0), (3, 0), (2, 2)],   # Em
    ] * 2
    ev = []
    for m, pat in enumerate(pats):
        for k, (s, f) in enumerate(pat):
            start = 4 * m + 0.5 * k
            # aynı telde bir sonraki vuruşa ya da ölçü sonuna kadar çınlar
            nxt = [0.5 * j for j in range(k + 1, 8) if pat[j][0] == s]
            end = 4 * m + (nxt[0] if nxt else 4)
            ev.append((start, end - start, [(s, f)]))
    return ev


def power():
    """İki notalı power chord'lar, çeyrekler (son ölçüde yarımlık)."""
    E5, G5, A5, C5 = [(0, 0), (1, 2)], [(0, 3), (1, 5)], [(0, 5), (1, 7)], [(1, 3), (2, 5)]
    bars = [[E5, E5, G5, A5], [C5, A5, G5, None]] * 2
    ev = []
    for m, bar in enumerate(bars):
        for b, ch in enumerate(bar):
            if ch is None:
                continue
            dur = 2 if b == 2 and bar[3] is None else 1
            ev.append((4 * m + b, dur, ch))
    return ev


EXERCISES = [
    ("01_akorlar", 60, "Açık akorlar (Sol, Do, Re, Mi minör), 2 tur", akorlar),
    ("02_gam", 80, "Do majör gam, 1. pozisyon", gam),
    ("03_pentatonik", 80, "La minör pentatonik, 5. pozisyon", pentatonik),
    ("04_arpej", 70, "Parmakla arpej (La minör, Do, Sol, Mi minör), 2 tur", arpej),
    ("05_power", 90, "Power chord riff, 2 tur", power),
]


def compact_tab(events, bars_per_line=2):
    """Okunması kolay tab: her sütun bir sekizlik, üstte vuruş sayımı."""
    n_bars = int(np.ceil(max(st + d for st, d, _ in events) / 4))
    cols = 8 * n_bars
    grid = [["---"] * cols for _ in range(6)]
    for start, _, notes in events:
        for s, f in notes:
            grid[s][int(round(start * 2))] = f"{f:-<3d}"
    names = ["E", "A", "D", "G", "B", "e"]
    count = "".join(f"{c:<3}" for c in "1+2+3+4+")
    lines = []
    for a in range(0, n_bars, bars_per_line):
        bars = range(a, min(a + bars_per_line, n_bars))
        lines.append("  " + " ".join(count for _ in bars))
        for s in range(5, -1, -1):
            row = "|".join("".join(grid[s][8 * b:8 * b + 8]) for b in bars)
            lines.append(f"{names[s]}|{row}|")
        lines.append("")
    return "\n".join(lines)


def to_notes(events, bpm):
    beat = 60.0 / bpm
    iv, pitches, strings, frets = [], [], [], []
    for start, dur, notes in events:
        for s, f in notes:
            iv.append((start * beat, (start + dur) * beat))
            pitches.append(OPEN[s] + f)
            strings.append(s)
            frets.append(f)
    return (np.array(iv), np.array(pitches), np.array(strings), np.array(frets))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, bpm, title, fn in EXERCISES:
        events = fn()
        notes = to_notes(events, bpm)
        iv, p, s, f = notes
        (OUT / f"{name}.txt").write_text(
            f"{title}  ({bpm} BPM, 4/4, her sütun bir sekizlik)\n\n{compact_tab(events)}",
            encoding="utf-8")
        (OUT / f"{name}.musicxml").write_text(to_musicxml(notes, bpm, title, simple=False), encoding="utf-8")
        gt = {"title": title, "bpm": bpm, "notes": [
            {"onset": round(float(a), 4), "offset": round(float(b), 4),
             "string": int(si), "fret": int(fi), "pitch": int(pi)}
            for (a, b), pi, si, fi in zip(iv, p, s, f)]}
        (OUT / f"{name}.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
        print(f"{name}: {len(p)} nota, {iv[:, 1].max():.1f} sn @ {bpm} BPM")


if __name__ == "__main__":
    main()
