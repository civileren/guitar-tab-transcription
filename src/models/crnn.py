"""CRNN + onset head (proposal, "Proposed Method" adım 2–3).

  girdi (B, 1, T, 192)  log-CQT segmenti
  CNN:   3 blok [Conv3x3-BN-ReLU x2, frekansta MaxPool 2]  -> zaman çözünürlüğü korunur
         (B, 64, T, 24) -> (B, T, 1536) -> Linear 256
  RNN:   2 katmanlı çift yönlü GRU (komşu frame'lerden bağlam)
  Çıktı: tab head   (B, T, 6, 21)  her tel için sessiz / perde 0–19
         onset head (B, T, 6)      o frame'de o telde nota başlıyor mu (logit)

Ablation için:
  use_rnn=False   -> GRU yerine frame başına MLP ("CNN only")
  onset head her zaman hesaplanır; "onset'siz" deneyde kaybı 0 ağırlıkla eğitilir.
"""
import torch
from torch import nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d((1, 2)))   # sadece frekans ekseninde küçült


class CRNN(nn.Module):
    def __init__(self, n_bins=192, num_strings=6, num_classes=21,
                 hidden=128, use_rnn=True, dropout=0.3):
        super().__init__()
        self.num_strings, self.num_classes = num_strings, num_classes
        self.cnn = nn.Sequential(conv_block(1, 32), conv_block(32, 64), conv_block(64, 64),
                                 nn.Dropout(dropout))
        n_feat = 64 * (n_bins // 8)
        self.proj = nn.Sequential(nn.Linear(n_feat, 256), nn.ReLU(), nn.Dropout(dropout))
        self.use_rnn = use_rnn
        if use_rnn:
            self.rnn = nn.GRU(256, hidden, num_layers=2, batch_first=True,
                              bidirectional=True, dropout=dropout)
        else:
            self.rnn = nn.Sequential(nn.Linear(256, 2 * hidden), nn.ReLU(), nn.Dropout(dropout))
        self.tab_head = nn.Linear(2 * hidden, num_strings * num_classes)
        self.onset_head = nn.Linear(2 * hidden, num_strings)

    def forward(self, x):
        """x: (B, 1, T, n_bins) -> (tab_logits (B,T,6,21), onset_logits (B,T,6))."""
        h = self.cnn(x)                                  # (B, C, T, F)
        B, C, T, F = h.shape
        h = self.proj(h.permute(0, 2, 1, 3).reshape(B, T, C * F))
        h = self.rnn(h)[0] if self.use_rnn else self.rnn(h)
        tab = self.tab_head(h).view(B, T, self.num_strings, self.num_classes)
        return tab, self.onset_head(h)
