# Eğitilmiş modeller

Her klasör bir deney yapılandırmasıdır: 6 fold modeli (`fold<k>.pt`, k numaralı oyuncu
eğitimde hiç görülmedi) ve eğitim ayarları + sonuçlar (`results.json`, `args` alanı).
Bütün modeller GuitarSet'te aynı oyuncu bölmesiyle eğitildi. Ayrıntılı sonuçlar ve yorumlar:
[results/README.md](../results/README.md).

| Klasör | Yapılandırma | Tab F (6 fold ort.) |
|---|---|---|
| `tabcnn` | TabCNN baseline (Wiggins & Kim, 2019), PyTorch kopyası | 0.746 |
| `crnn` | CRNN: CNN + BiGRU + onset head | 0.775 |
| `crnn_no_onset` | Ablation: onset head yok | 0.778 |
| `crnn_cnn_only` | Ablation: RNN yok (CNN + MLP) | 0.776 |
| `crnn_play1` | CRNN + playability loss, ağırlık 1 | 0.766 |
| `crnn_play5` | CRNN + playability loss, ağırlık 5 | 0.777 |
| **`crnn_play5_aug`** | **Final model**: playability 5 + kayıt koşulu augmentation | 0.775 |
| `crnn_play5_augeq` | + EQ eğimi augmentation (negatif sonuç) | 0.771 |
| `crnn_play5_augmix` | + şarkı karışımı (MUSDB davul/bas/vokal) augmentation | 0.765 |

Frame metriklerinde farklar küçük. Ablation'ların asıl farkı nota seviyesi metriklerinde,
el açıklığında ve gerçek/şarkı kayıtlarında ortaya çıkıyor (bkz. results/README.md).

Kullanım (CRNN varyantları; fold modellerinin ortalaması alınır):

```
python scripts/transcribe.py kayit.wav --model models/crnn_no_onset
```

Bir kaydı ölçmek için, o kaydın oyuncusunu görmemiş fold modelini kullanın (oyuncu k →
`fold<k>.pt`); diğer fold'lar o oyuncuyu eğitimde görmüştür. TabCNN için
`src/models/tabcnn.py` içindeki `TabCNN` sınıfı ve `scripts/train_tabcnn.py` kullanılır.
