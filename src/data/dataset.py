"""GuitarSet için PyTorch Dataset (oyuncuya göre bölünmüş).

scripts/preprocess.py'nin ürettiği data/processed/*.npz dosyalarını okur.
Dosya adının ilk iki hanesi oyuncu numarasıdır (00_..., 05_...).

İki mod var:
  mode="context"  TabCNN gibi: her örnek tek bir frame. Girdi, o frame'in
                  etrafındaki context_frames'lik CQT penceresi
                  (1, context_frames, n_bins); etiket (6,).
  mode="segment"  CRNN için: her örnek segment_frames uzunluğunda bir parça.
                  Girdi (1, segment_frames, n_bins); etiket (segment_frames, 6).

Etiket değerleri: 0 = sessiz, k = perde k-1 (21 sınıf). Kayıp fonksiyonu
olarak doğrudan nn.CrossEntropyLoss kullanılabilir.

log_scale=True verilirse CQT log1p ile sıkıştırılır. TabCNN ham genlik
kullandığı için baseline'da varsayılan False.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PLAYERS = range(6)


def player_of(track_id):
    return int(track_id[:2])


def split_track_ids(processed_dir, split, test_player, val_player=None):
    """split: 'train' | 'val' | 'test'. val_player None ise val boştur."""
    ids = sorted(f.stem for f in Path(processed_dir).glob("*.npz"))
    if split == "test":
        keep = {test_player}
    elif split == "val":
        keep = {val_player} if val_player is not None else set()
    elif split == "train":
        keep = set(PLAYERS) - {test_player, val_player}
    else:
        raise ValueError(split)
    return [t for t in ids if player_of(t) in keep]


class GuitarSetDataset(Dataset):
    def __init__(self, processed_dir, split, test_player, val_player=None,
                 mode="segment", segment_frames=200, context_frames=9,
                 log_scale=False):
        if mode not in ("segment", "context"):
            raise ValueError(mode)
        self.mode = mode
        self.segment_frames = segment_frames
        self.context_frames = context_frames
        self.track_ids = split_track_ids(processed_dir, split, test_player, val_player)
        if not self.track_ids:
            raise ValueError(f"'{split}' için kayıt bulunamadı ({processed_dir})")

        self.cqt, self.tab, self.onset = [], [], []
        for tid in self.track_ids:
            d = np.load(Path(processed_dir) / f"{tid}.npz")
            cqt = d["cqt"]
            if log_scale:
                cqt = np.log1p(cqt).astype(np.float32)
            self.cqt.append(cqt)
            self.tab.append(d["tab"].astype(np.int64))
            self.onset.append(d["onset"].astype(np.float32))

        # (kayıt, başlangıç frame'i) indeksi
        self.index = []
        for i, tab in enumerate(self.tab):
            n = len(tab)
            if mode == "context":
                self.index += [(i, t) for t in range(n)]
            else:
                self.index += [(i, t) for t in range(0, n, segment_frames)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        i, t = self.index[idx]
        cqt, tab, onset = self.cqt[i], self.tab[i], self.onset[i]
        if self.mode == "context":
            half = self.context_frames // 2
            lo, hi = t - half, t + half + 1
            win = cqt[max(lo, 0):min(hi, len(cqt))]
            # kayıt kenarlarında sıfırla doldur (TabCNN da öyle yapıyor)
            win = np.pad(win, ((max(0, -lo), max(0, hi - len(cqt))), (0, 0)))
            return torch.from_numpy(win)[None], torch.from_numpy(tab[t])

        L = self.segment_frames
        x, y, o = cqt[t:t + L], tab[t:t + L], onset[t:t + L]
        pad = L - len(x)
        mask = np.ones(L, dtype=bool)
        if pad:
            x = np.pad(x, ((0, pad), (0, 0)))
            y = np.pad(y, ((0, pad), (0, 0)))
            o = np.pad(o, ((0, pad), (0, 0)))
            mask[L - pad:] = False
        return {"cqt": torch.from_numpy(x)[None], "tab": torch.from_numpy(y),
                "onset": torch.from_numpy(o), "mask": torch.from_numpy(mask),
                "track_id": self.track_ids[i]}


def load_context_frames(processed_dir, track_ids, context_frames=9, log_scale=False,
                        cqt_dir=None):
    """Hızlı eğitim için: bütün kayıtları tek diziye yükler.

    GuitarSetDataset(mode="context") her frame için Python'da pencere kestiği
    için yavaştır. Bu fonksiyon her kaydı context_frames//2 kadar sıfırla
    doldurup uç uca ekler; pencereler sonra GPU'da indeksle kesilir:
        windows = cqt[centers[:, None] + offsets[None, :]]

    Dönüş: cqt (N_toplam, n_bins), centers (N_frame,), tab (N_frame, 6),
           track_slices {track_id: (başlangıç, bitiş)} (tab içindeki aralık)
    cqt_dir verilirse CQT oradan okunur (ör. telefon koşulu), etiketler processed_dir'den.
    """
    half = context_frames // 2
    cqts, centers, tabs, slices = [], [], [], {}
    offset, n = 0, 0
    for tid in track_ids:
        d = np.load(Path(processed_dir) / f"{tid}.npz")
        c = np.load(Path(cqt_dir) / f"{tid}.npz")["cqt"] if cqt_dir else d["cqt"]
        c = np.log1p(c) if log_scale else c
        T = len(c)
        cqts.append(np.pad(c, ((half, half), (0, 0))).astype(np.float32))
        centers.append(offset + half + np.arange(T))
        tabs.append(d["tab"].astype(np.int64))
        slices[tid] = (n, n + T)
        offset += T + 2 * half
        n += T
    return (np.concatenate(cqts), np.concatenate(centers), np.concatenate(tabs), slices)
