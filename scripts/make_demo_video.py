"""Demo videosu: modelin gerçek bir kayıtta ürettiği tabı sesle eşzamanlı gösterir.

Bölümler: başlık, problem (aynı nota 5 yerde), sistem akışı, temiz kayıtta canlı tab,
aynı parçanın telefonla kaydında canlı tab, el açıklığı örneği (TabCNN vs bizim model),
sonuç grafiği, kapanış.

Canlı tab bölümlerinde parça, o oyuncuyu eğitimde görmemiş fold modeliyle çözülür
(models/crnn_play5_aug/fold<oyuncu>.pt); yani ekrandaki sonuç test sonucudur.
Nota renkleri: yeşil = doğru tel ve perde, kırmızı = yanlış, gri çerçeve = kaçırılan.

Gerekenler: data/processed, data/phone_real (playlist.wav, raw/yakin.*), ffmpeg.
Kullanım:
  python scripts/make_demo_video.py --out demo/demo_video.mp4
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import librosa
import matplotlib
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_rerecord import (MODELS, PL, find_beeps, load_any, refine,  # noqa: E402
                           run_model, segment_cqt)
from src.data.labels import tab_to_notes  # noqa: E402

W, H, FPS = 1920, 1080, 30
AUDIO_SR = 44100
BG = (25, 25, 25)            # #191919
TEXT = (239, 239, 239)       # #efefef
TEXT2 = (156, 156, 156)      # #9c9c9c
GRID = (70, 70, 70)
GOOD = (10, 172, 35)         # status good  #0aac23
BAD = (220, 60, 61)          # status critical #dc3c3d
ACCENT = (51, 140, 237)      # kategorik 1 (mavi) #338ced
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05"]   # kategorik 1-4, koyu tema
FONTS = Path("C:/Windows/Fonts")
OPEN = [40, 45, 50, 55, 59, 64]
STRING_NAMES = ["E", "A", "D", "G", "B", "e"]
FINAL = "CRNN + playability + aug"


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


F_TITLE = font("georgia.ttf", 72)
F_H2 = font("georgia.ttf", 52)
F_BODY = font("segoeui.ttf", 36)
F_SMALL = font("segoeui.ttf", 28)
F_TINY = font("segoeui.ttf", 22)
F_BOLD = font("segoeuib.ttf", 36)
F_FRET = font("consolab.ttf", 26)


def blank():
    return Image.new("RGB", (W, H), BG)


def text_c(d, y, s, f, fill=TEXT):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2, y), s, font=f, fill=fill)


def fade(img, t, dur, fin=0.4, fout=0.4):
    """Görüntüyü bölüm başında/sonunda arka plana doğru karartır."""
    a = min(1.0, t / fin if fin else 1.0, (dur - t) / fout if fout else 1.0)
    if a >= 1:
        return img
    return Image.blend(Image.new("RGB", img.size, BG), img, max(0.0, a))


# ---------------------------------------------------------------- veri hazırlığı

def prepare(clip_idx, device):
    """Temiz ve telefon koşulu için tahmin, GT ve CQT; ayrıca ses parçaları."""
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    man = json.load(open(PL / "playlist.json", encoding="utf-8"))
    c = man["clips"][clip_idx]
    d = np.load(ROOT / "data/processed" / f"{c['track']}.npz")
    f0 = int(np.ceil(c["src_start"] * sr / hop))
    n = int(np.floor((c["src_start"] + c["dur"]) * sr / hop)) - f0 - 1
    t0 = f0 * hop / sr
    gt, go = d["tab"][f0:f0 + n].astype(np.int64), d["onset"][f0:f0 + n]

    ref, _ = librosa.load(PL / "playlist.wav", sr=sr, mono=True)
    ref_hi, _ = librosa.load(PL / "playlist.wav", sr=AUDIO_SR, mono=True)
    rec_path = next((PL / "raw").glob("yakin.*"))
    rec = load_any(rec_path, sr)
    rec_hi = load_any(rec_path, AUDIO_SR)
    b0, b1 = find_beeps(rec, sr)
    rate = (b1 - b0) / (man["beep_end"] - man["beep_start"])
    guess = b0 + (c["playlist_start"] - man["beep_start"]) * rate
    pl_ref = ref[int(c["playlist_start"] * sr): int((c["playlist_start"] + c["dur"]) * sr)]
    rec_start = refine(pl_ref, rec, sr, guess, c["dur"])

    out = {"track": c["track"], "player": c["player"], "sr": sr, "hop": hop, "n": n,
           "gt": gt, "go": go}
    starts = {"clean": (ref, ref_hi, c["playlist_start"] + (t0 - c["src_start"])),
              "phone": (rec, rec_hi, rec_start + (t0 - c["src_start"]))}
    mpath, kind = MODELS[FINAL]
    for cond, (y, y_hi, st) in starts.items():
        cqt = segment_cqt(y, sr, st, n, cfg)
        tab, on = run_model(kind, mpath, c["player"], cqt, device)
        a = int(round(st * AUDIO_SR))
        audio = y_hi[a: a + int(n * hop / sr * AUDIO_SR)]
        out[cond] = {"tab": tab, "onset": on, "cqt": cqt[43:-43], "audio": audio}
    return out


def match_notes(pred_notes, gt_notes, tol=0.05):
    """Tahmin notası doğru mu (aynı tel+perde, onset farkı <= tol); kaçırılan GT notaları."""
    piv, _, ps, pf = pred_notes
    giv, _, gs, gf = gt_notes
    used = np.zeros(len(giv), bool)
    ok = np.zeros(len(piv), bool)
    for i in range(len(piv)):
        cand = np.where((gs == ps[i]) & (gf == pf[i]) & ~used
                        & (np.abs(giv[:, 0] - piv[i, 0]) <= tol))[0]
        if len(cand):
            j = cand[np.argmin(np.abs(giv[cand, 0] - piv[i, 0]))]
            used[j] = ok[i] = True
    return ok, ~used


def frame_tab_f(pred, gt):
    tp = np.sum((pred == gt) & (gt > 0))
    p, g = np.sum(pred > 0), np.sum(gt > 0)
    return 2 * tp / max(p + g, 1)


def find_span_example(device):
    """Temiz playlist'te TabCNN'in el açıklığını aştığı, bizim modelin doğru bulduğu bir an."""
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml", encoding="utf-8"))
    sr, hop = cfg["audio"]["sample_rate"], cfg["cqt"]["hop_length"]
    man = json.load(open(PL / "playlist.json", encoding="utf-8"))
    ref, _ = librosa.load(PL / "playlist.wav", sr=sr, mono=True)

    def span(row):
        f = row[row > 1] - 1          # açık teller hariç basılan perdeler
        return int(f.max() - f.min()) if len(f) >= 2 else 0

    best = None
    for c in man["clips"]:
        d = np.load(ROOT / "data/processed" / f"{c['track']}.npz")
        f0 = int(np.ceil(c["src_start"] * sr / hop))
        n = int(np.floor((c["src_start"] + c["dur"]) * sr / hop)) - f0 - 1
        t0 = f0 * hop / sr
        gt = d["tab"][f0:f0 + n].astype(np.int64)
        cqt = segment_cqt(ref, sr, c["playlist_start"] + (t0 - c["src_start"]), n, cfg)
        tc, _ = run_model("tabcnn", MODELS["TabCNN"][0], c["player"], cqt, device)
        ours, _ = run_model("crnn", MODELS[FINAL][0], c["player"], cqt, device)
        for t in range(n):
            g = gt[t]
            if np.sum(g > 0) < 3 or not np.array_equal(ours[t], g):
                continue
            s = span(tc[t])
            if s >= 5 and np.sum(tc[t] > 0) >= 3:
                # aynı akorun birkaç frame sürmesini tercih et (titreme değil)
                stable = sum(np.array_equal(tc[k], tc[t]) for k in range(max(0, t - 3), min(n, t + 4)))
                score = s + stable
                if best is None or score > best[0]:
                    best = (score, c["track"], t, tc[t].copy(), ours[t].copy(), g.copy())
    return best


# ---------------------------------------------------------------- sahneler

def scene_title(t, dur):
    im = blank()
    d = ImageDraw.Draw(im)
    text_c(d, 330, "Polyphonic Guitar Transcription", F_TITLE)
    text_c(d, 420, "to Tablature", F_TITLE)
    d.line([(W / 2 - 120, 540), (W / 2 + 120, 540)], fill=ACCENT, width=3)
    text_c(d, 590, "CENG 481 · Artificial Neural Networks", F_BODY, TEXT2)
    text_c(d, 645, "Eren Civil  ·  Yusuf Çağlayan", F_BODY)
    text_c(d, 700, "Instructor: Serdar Arslan", F_SMALL, TEXT2)
    return fade(im, t, dur)


def draw_fretboard(d, x0, y0, w, h, frets=20, label=True):
    """Yatay sap: üstte ince e teli, altta kalın E teli."""
    fw = w / frets
    for k in range(frets + 1):
        x = x0 + k * fw
        d.line([(x, y0), (x, y0 + h)], fill=GRID if k else TEXT2, width=2 if k else 6)
    for k in (3, 5, 7, 9, 15, 17, 19):
        if k <= frets:
            d.ellipse([x0 + (k - .5) * fw - 7, y0 + h / 2 - 7, x0 + (k - .5) * fw + 7, y0 + h / 2 + 7],
                      fill=(55, 55, 55))
    for s in range(6):
        y = y0 + h - s * h / 5
        d.line([(x0, y), (x0 + w, y)], fill=TEXT2, width=1 + (5 - s) // 2)
        if label:
            d.text((x0 - 85, y - 16), STRING_NAMES[s], font=F_SMALL, fill=TEXT2)
    if label:
        for k in (0, 5, 10, 15):
            if k <= frets:
                lab = str(k)
                d.text(((x0 + (k - .5) * fw if k else x0 - 32) - d.textlength(lab, font=F_TINY) / 2, y0 + h + 14), lab,
                       font=F_TINY, fill=TEXT2)
    return fw


def dot(d, x0, y0, h, fw, s, fret, fill, r=22, text=None):
    y = y0 + h - s * h / 5
    x = x0 + (fret - .5) * fw if fret > 0 else x0 - 32   # perde k: (k-1) ile k teli arası
    d.ellipse([x - r, y - r, x + r, y + r], fill=fill)
    lab = text if text is not None else str(fret)
    d.text((x - d.textlength(lab, font=F_FRET) / 2, y - 15), lab, font=F_FRET, fill=(255, 255, 255))


def scene_problem(t, dur):
    im = blank()
    d = ImageDraw.Draw(im)
    text_c(d, 90, "Why is guitar harder than piano?", F_H2)
    text_c(d, 175, "The same pitch can be played at up to five places on the neck.", F_BODY, TEXT2)
    x0, y0, w, h = 200, 360, 1560, 330
    fw = draw_fretboard(d, x0, y0, w, h)
    pos = [(s, 64 - OPEN[s]) for s in range(6) if 0 <= 64 - OPEN[s] <= 19]
    shown = min(len(pos), int(t / 0.6) + 1)
    for s, f in pos[::-1][:shown]:
        dot(d, x0, y0, h, fw, s, f, ACCENT)
    text_c(d, 790, "E4 (330 Hz): 5 possible positions", F_BOLD)
    text_c(d, 860, "A pitch detector says which notes. A tab also needs which string and fret.",
           F_SMALL, TEXT2)
    return fade(im, t, dur)


def scene_pipeline(t, dur):
    im = blank()
    d = ImageDraw.Draw(im)
    text_c(d, 90, "How the system works", F_H2)
    steps = [("Audio", "phone or studio"), ("CQT", "spectrogram"), ("CNN", "local patterns"),
             ("BiGRU", "time context"), ("Two heads", "fret per string\n+ note onset"),
             ("Tab", "MusicXML / text")]
    n = len(steps)
    bw, bh, gap = 240, 170, 56
    x = (W - (n * bw + (n - 1) * gap)) / 2
    y = 420
    shown = min(n, int(t / 0.7) + 1)
    for i, (a, b) in enumerate(steps[:shown]):
        bx = x + i * (bw + gap)
        col = ACCENT if a in ("CNN", "BiGRU", "Two heads") else (70, 70, 70)
        d.rounded_rectangle([bx, y, bx + bw, y + bh], radius=16, outline=col, width=3)
        d.text((bx + bw / 2 - d.textlength(a, font=F_BOLD) / 2, y + 30), a, font=F_BOLD, fill=TEXT)
        for k, line in enumerate(b.split("\n")):
            d.text((bx + bw / 2 - d.textlength(line, font=F_TINY) / 2, y + 90 + k * 28), line,
                   font=F_TINY, fill=TEXT2)
        if i < n - 1 and i + 1 < shown:
            ax = bx + bw + 8
            d.line([(ax, y + bh / 2), (ax + gap - 16, y + bh / 2)], fill=TEXT2, width=3)
            d.polygon([(ax + gap - 16, y + bh / 2 - 8), (ax + gap - 6, y + bh / 2),
                       (ax + gap - 16, y + bh / 2 + 8)], fill=TEXT2)
    d.text((x + 2 * (bw + gap), y + bh + 40), "CRNN, trained on GuitarSet (6 players, 3 h)",
           font=F_SMALL, fill=TEXT2)
    if t > 4.5:
        text_c(d, 760, "Our addition: a playability loss that penalises chords",
               F_BODY)
        text_c(d, 815, "no hand can stretch, plus noise / reverb / phone augmentation.",
               F_BODY)
    return fade(im, t, dur)


class LiveTab:
    """Sesle eşzamanlı kayan CQT ve tab."""
    PX = 300                 # saniye başına piksel
    PLAY_X = 420             # oynatma çizgisinin x'i
    CQT_Y, CQT_H = 230, 300
    TAB_Y, TAB_GAP = 610, 56
    LEFT = 110

    def __init__(self, data, cond, title, subtitle):
        self.title, self.subtitle = title, subtitle
        sr, hop = data["sr"], data["hop"]
        self.fd = hop / sr
        p = data[cond]
        self.dur = data["n"] * self.fd
        pred_notes = tab_to_notes(p["tab"], sr, hop, onset=p["onset"])
        keep = (pred_notes[0][:, 1] - pred_notes[0][:, 0]) >= 0.05
        pred_notes = tuple(a[keep] for a in pred_notes)
        gt_notes = tab_to_notes(data["gt"], sr, hop, onset=data["go"])
        self.ok, self.missed = match_notes(pred_notes, gt_notes)
        self.pred, self.gtn = pred_notes, gt_notes
        self.tab_f = frame_tab_f(p["tab"], data["gt"])
        self.note_acc = (self.ok.sum(), len(self.ok), len(gt_notes[0]))
        # CQT şeridi (renk haritası, log ölçek, alçak frekans altta)
        c = np.log1p(p["cqt"]).T[::-1]
        c = c / max(np.percentile(c, 99.5), 1e-6)
        rgb = (matplotlib.colormaps["magma"](np.clip(c, 0, 1))[..., :3] * 255).astype(np.uint8)
        strip = Image.fromarray(rgb).resize((int(self.dur * self.PX), self.CQT_H), Image.BILINEAR)
        self.strip = strip

    def x_of(self, sec, now):
        return self.LEFT + self.PLAY_X + (sec - now) * self.PX

    def frame(self, t, dur):
        now = t
        im = blank()
        d = ImageDraw.Draw(im)
        d.text((self.LEFT, 50), self.title, font=F_H2, fill=TEXT)
        d.text((self.LEFT, 125), self.subtitle, font=F_SMALL, fill=TEXT2)
        # CQT
        vis_w = W - self.LEFT - 60
        sx = int(round((now - self.PLAY_X / self.PX) * self.PX))
        a, b = max(0, sx), min(self.strip.width, sx + vis_w)
        if b > a:
            im.paste(self.strip.crop((a, 0, b, self.CQT_H)), (self.LEFT + (a - sx), self.CQT_Y))
        d.rectangle([self.LEFT, self.CQT_Y, self.LEFT + vis_w, self.CQT_Y + self.CQT_H],
                    outline=(60, 60, 60))
        d.text((self.LEFT, self.CQT_Y - 38), "Input: CQT spectrogram (low notes at the bottom)",
               font=F_TINY, fill=TEXT2)
        # tab çizgileri: üstte e, altta E
        d.text((self.LEFT, self.TAB_Y - 62), "Model output (tablature)", font=F_TINY, fill=TEXT2)
        ys = {s: self.TAB_Y + (5 - s) * self.TAB_GAP for s in range(6)}
        for s, y in ys.items():
            d.line([(self.LEFT + 40, y), (self.LEFT + vis_w, y)], fill=(80, 80, 80), width=2)
            d.text((self.LEFT, y - 17), STRING_NAMES[s], font=F_SMALL, fill=TEXT2)
        lo, hi = now - self.PLAY_X / self.PX - 0.2, now + (vis_w - self.PLAY_X) / self.PX
        giv, _, gs, gf = self.gtn
        for i in np.where(self.missed & (giv[:, 0] > lo) & (giv[:, 0] < hi))[0]:
            x, y = self.x_of(giv[i, 0], now), ys[gs[i]]
            if x < self.LEFT + 40:
                continue
            lab = str(gf[i])
            tw = d.textlength(lab, font=F_FRET)
            d.rounded_rectangle([x - 4, y - 19, x + tw + 6, y + 19], radius=6, fill=BG,
                                outline=(120, 120, 120), width=2)
            d.text((x + 1, y - 15), lab, font=F_FRET, fill=(140, 140, 140))
        piv, _, ps, pf = self.pred
        for i in np.where((piv[:, 1] > lo) & (piv[:, 0] < hi))[0]:
            x0, x1, y = self.x_of(piv[i, 0], now), self.x_of(piv[i, 1], now), ys[ps[i]]
            if x1 < self.LEFT + 40:
                continue
            col = GOOD if self.ok[i] else BAD
            sounding = piv[i, 0] <= now < piv[i, 1]
            d.line([(max(x0, self.LEFT + 40), y), (x1, y)], fill=col, width=6 if sounding else 4)
            if x0 >= self.LEFT + 40:
                lab = str(pf[i])
                tw = d.textlength(lab, font=F_FRET)
                d.rounded_rectangle([x0 - 4, y - 19, x0 + tw + 6, y + 19], radius=6, fill=col,
                                    outline=(255, 255, 255) if sounding else col, width=2)
                d.text((x0 + 1, y - 15), lab, font=F_FRET, fill=(255, 255, 255))
        px = self.LEFT + self.PLAY_X
        d.line([(px, self.CQT_Y - 6), (px, ys[0] + 30)], fill=(255, 255, 255), width=2)
        # lejant ve skor
        ly = 950
        items = [(GOOD, "correct string + fret"), (BAD, "wrong"), (None, "missed (from human tab)")]
        x = self.LEFT
        for col, lab in items:
            if col:
                d.rounded_rectangle([x, ly + 4, x + 30, ly + 30], radius=5, fill=col)
            else:
                d.rounded_rectangle([x, ly + 4, x + 30, ly + 30], radius=5, outline=(120, 120, 120),
                                    width=2)
            d.text((x + 42, ly), lab, font=F_SMALL, fill=TEXT)
            x += 42 + d.textlength(lab, font=F_SMALL) + 50
        ok, npred, ngt = self.note_acc
        s = f"Frame tab F1 = {self.tab_f:.2f}   ·   notes correct: {ok} of {ngt}"
        d.text((W - 60 - d.textlength(s, font=F_BOLD), ly - 4), s, font=F_BOLD, fill=TEXT)
        return fade(im, t, dur, 0.3, 0.5)


def scene_span(ex):
    _, track, t, tc, ours, gt = ex

    def f(t_, dur):
        im = blank()
        d = ImageDraw.Draw(im)
        text_c(d, 70, "Playability: can a hand actually play it?", F_H2)
        names = " ".join(librosa.midi_to_note(OPEN[s_] + int(gt[s_]) - 1, unicode=False)
                         for s_ in range(6) if gt[s_] > 0)
        text_c(d, 150, f"Same moment of {track.split('_', 1)[1]}. All three play the same notes ({names});",
               F_SMALL, TEXT2)
        text_c(d, 195, "only the positions differ.", F_SMALL, TEXT2)
        panels = [("Baseline (TabCNN)", tc, BAD), ("Our model", ours, GOOD), ("Human tab (GuitarSet)", gt, ACCENT)]
        pw, gap = 520, 60
        x = (W - (3 * pw + 2 * gap)) / 2
        for k, (name, row, col) in enumerate(panels):
            if t_ < 0.8 * k:
                continue
            bx = x + k * (pw + gap)
            pf_ = [int(v) - 1 for v in row if v > 1]
            lo_f = max(1, min(pf_) - 1) if pf_ else 1
            hi_f = max(lo_f + 8, max(pf_) + 1) if pf_ else lo_f + 8
            nf = hi_f - lo_f + 1           # gösterilen perde sayısı
            y0, h = 380, 300
            d.text((bx + pw / 2 - d.textlength(name, font=F_BOLD) / 2, 280), name, font=F_BOLD, fill=TEXT)
            fw = (pw - 60) / nf
            for j in range(nf + 1):
                xx = bx + 60 + j * fw
                d.line([(xx, y0), (xx, y0 + h)], fill=GRID, width=2)
            for s in range(6):
                yy = y0 + h - s * h / 5
                d.line([(bx + 60, yy), (bx + pw, yy)], fill=TEXT2, width=1 + (5 - s) // 2)
                d.text((bx + 2, yy - 16), STRING_NAMES[s], font=F_TINY, fill=TEXT2)
            step = 1 if nf <= 10 else 2
            for j in range(0, nf, step):
                lab = str(lo_f + j)
                d.text((bx + 60 + (j + .5) * fw - d.textlength(lab, font=F_TINY) / 2, y0 + h + 12), lab,
                       font=F_TINY, fill=TEXT2)
            pressed = []
            for s in range(6):
                if row[s] == 0:
                    continue
                fret = int(row[s]) - 1
                yy = y0 + h - s * h / 5
                if fret == 0:
                    xx = bx + 60 - 22
                else:
                    xx = bx + 60 + (fret - lo_f + .5) * fw
                    pressed.append(fret)
                r = min(20, fw / 2 - 2)
                d.ellipse([xx - r, yy - r, xx + r, yy + r], fill=col)
                lab = str(fret)
                d.text((xx - d.textlength(lab, font=F_TINY) / 2, yy - 13), lab, font=F_TINY, fill=(255, 255, 255))
            span = (max(pressed) - min(pressed)) if len(pressed) >= 2 else 0
            msg = f"hand span: {span} frets"
            d.text((bx + pw / 2 - d.textlength(msg, font=F_BODY) / 2, y0 + h + 60), msg, font=F_BODY,
                   fill=TEXT)
        if t_ > 2.4:
            text_c(d, 900, "Chords within a playable hand span (GuitarSet test):  TabCNN 89%  ·  ours 98%",
                   F_BODY)
        return fade(im, t_, dur)
    return f


def chart_image(res):
    import matplotlib.pyplot as plt
    conds = [("temiz (playlist)", "Clean audio"), ("yakin", "Phone, 50 cm"), ("uzak", "Phone, 3 m, noisy")]
    models = [("TabCNN", "TabCNN (baseline)"), ("CRNN", "CRNN"), ("CRNN + playability", "+ playability loss"),
              (FINAL, "+ augmentation (final)")]
    fig, ax = plt.subplots(figsize=(15.5, 6.6), dpi=100)
    fig.patch.set_facecolor("#191919")
    ax.set_facecolor("#191919")
    bw = 0.2
    for i, (key, lab) in enumerate(models):
        xs = np.arange(len(conds)) + (i - 1.5) * (bw + 0.012)
        vals = [res[c][key]["tab_f"] for c, _ in conds]
        ax.bar(xs, vals, bw, color=SERIES[i], label=lab, edgecolor="#191919", linewidth=2)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", va="bottom", color="#efefef", fontsize=13)
    ax.set_xticks(np.arange(len(conds)), [c for _, c in conds], color="#efefef", fontsize=17)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("Tab F1 (correct string + fret)", color="#9c9c9c", fontsize=15)
    ax.tick_params(axis="y", colors="#9c9c9c", labelsize=13)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, color="#333333", linewidth=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    leg = ax.legend(frameon=False, fontsize=15, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    for tx in leg.get_texts():
        tx.set_color("#efefef")
    fig.tight_layout()
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img


def scene_results(chart):
    def f(t, dur):
        im = blank()
        d = ImageDraw.Draw(im)
        text_c(d, 50, "Results on 12 unseen-player clips, real phone re-recordings", F_H2)
        im.paste(chart, ((W - chart.width) // 2, 150))
        text_c(d, 840, "Clean GuitarSet (6-fold, 3 seeds): tab F1 0.77, right string chosen 93% of the time.",
               F_SMALL, TEXT2)
        text_c(d, 890, "Phone audio is much harder; augmentation is what keeps the model usable there.",
               F_SMALL, TEXT2)
        text_c(d, 940, "Phone test: GuitarSet clips played on a loudspeaker and recorded with a phone.",
               F_TINY, TEXT2)
        return fade(im, t, dur)
    return f


def scene_end(t, dur):
    im = blank()
    d = ImageDraw.Draw(im)
    text_c(d, 300, "Summary", F_H2)
    lines = ["Audio in, playable guitar tab out (web demo + MusicXML export).",
             "Beats the TabCNN baseline on tab accuracy and on playability.",
             "Honest limit: phone recordings still lose a lot of accuracy.",
             "Code, results and models: github.com/civileren/guitar-tab-transcription"]
    for i, s in enumerate(lines):
        if t > 0.5 * i:
            text_c(d, 420 + i * 75, s, F_BODY if i < 3 else F_SMALL, TEXT if i < 3 else TEXT2)
    return fade(im, t, dur, 0.4, 0.8)


def caption_card(title, body):
    def f(t, dur):
        im = blank()
        d = ImageDraw.Draw(im)
        text_c(d, 430, title, F_H2)
        for i, line in enumerate(body):
            text_c(d, 530 + i * 55, line, F_BODY, TEXT2)
        return fade(im, t, dur)
    return f


# ---------------------------------------------------------------- montaj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=int, default=2, help="playlist.json içindeki parça sırası")
    ap.add_argument("--out", default="demo/demo_video.mp4")
    ap.add_argument("--preview", action="store_true", help="her bölümden tek kare PNG yaz")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = prepare(args.clip, device)
    span_ex = find_span_example(device)
    res = json.load(open(ROOT / "results/rerecord.json", encoding="utf-8"))["results"]
    player = data["player"]
    track = data["track"].split("_", 1)[1]

    clean = LiveTab(data, "clean", "Live demo: clean recording",
                    f"GuitarSet clip {track}, player {player:02d}. This player was never seen in training.")
    phone = LiveTab(data, "phone", "Same clip, recorded with a phone",
                    "Played on a loudspeaker, recorded from 50 cm. Note how the bass fades in the spectrogram.")
    scenes = [  # (çizici, süre, ses)
        (scene_title, 5.0, None),
        (scene_problem, 8.0, None),
        (scene_pipeline, 9.0, None),
        (caption_card("Live demo", ["Green: right string and fret.   Red: wrong.",
                                    "Grey outline: a note the model missed."]), 3.5, None),
        (clean.frame, clean.dur, data["clean"]["audio"]),
        (phone.frame, phone.dur, data["phone"]["audio"]),
    ]
    if span_ex is not None:
        scenes.append((scene_span(span_ex), 7.0, None))
    scenes += [(scene_results(chart_image(res)), 9.0, None), (scene_end, 7.0, None)]

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.preview:
        for i, (fn, dur, _) in enumerate(scenes):
            fn(dur * 0.7, dur).save(out.with_name(f"preview_{i}.png"))
        print("önizleme yazıldı:", out.parent)
        return

    # ses: sahne sürelerine göre sessizlik + parça sesi (kısa fade)
    nframes = [int(round(dur * FPS)) for _, dur, _ in scenes]
    audio = []
    for (fn, dur, a), nf in zip(scenes, nframes):
        n = int(round(nf / FPS * AUDIO_SR))
        seg = np.zeros(n, np.float32)
        if a is not None:
            a = a[:n] / max(np.abs(a).max(), 1e-6) * 0.8
            r = int(0.05 * AUDIO_SR)
            env = np.ones(len(a))
            env[:r], env[-r:] = np.linspace(0, 1, r), np.linspace(1, 0, r)
            seg[:len(a)] = a * env
        audio.append(seg)
    wav = out.with_suffix(".tmp.wav")
    import soundfile as sf
    sf.write(wav, np.concatenate(audio), AUDIO_SR)

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(wav),
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for (fn, dur, _), nf in zip(scenes, nframes):
        for k in range(nf):
            proc.stdin.write(fn(k / FPS, dur).tobytes())
    proc.stdin.close()
    proc.wait()
    wav.unlink()
    print(f"yazıldı: {out} ({sum(nframes) / FPS:.1f} sn)")
    print(f"temiz: tab F {clean.tab_f:.3f}, nota {clean.note_acc}; telefon: tab F {phone.tab_f:.3f}, "
          f"nota {phone.note_acc}")


if __name__ == "__main__":
    main()
