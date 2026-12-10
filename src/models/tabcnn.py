"""TabCNN (Wiggins & Kim, 2019) PyTorch karşılığı.

Orijinal Keras modeliyle (andywiggins/tab-cnn, model/TabCNN.py) aynı katmanlar:
  girdi (1, 192 frekans, 9 frame)
  Conv 3x3 32 + ReLU -> Conv 3x3 64 + ReLU -> Conv 3x3 64 + ReLU   (padding yok)
  MaxPool 2x2 -> Dropout 0.25 -> Flatten (64 x 93 x 1 = 5952)
  Dense 128 + ReLU -> Dropout 0.5 -> Dense 6*21
  çıktı (6 tel, 21 sınıf). Softmax'ı kayıp fonksiyonu (CrossEntropy) uygular.
"""
import torch
from torch import nn


class TabCNN(nn.Module):
    def __init__(self, n_bins=192, context=9, num_strings=6, num_classes=21):
        super().__init__()
        self.num_strings, self.num_classes = num_strings, num_classes
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(),
            nn.Conv2d(32, 64, 3), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25), nn.Flatten())
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, n_bins, context)).shape[1]
        self.head = nn.Sequential(
            nn.Linear(n_flat, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_strings * num_classes))

    def forward(self, x):
        """x: (B, 1, n_bins, context) -> logits (B, 6, 21)."""
        return self.head(self.features(x)).view(-1, self.num_strings, self.num_classes)
