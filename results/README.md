# Sonuçlar

## TabCNN baseline (6 fold, oyuncuya göre bölme)

`python scripts/train_tabcnn.py` · 8 epoch · batch 128 · Adadelta · RTX 4070 Laptop'ta ~26 dk.
Ham sayılar: [tabcnn_baseline.json](tabcnn_baseline.json).

Frame seviyesi metrikler, 6 fold ortalaması ± std:

| | Pitch P | Pitch R | Pitch F | Tab P | Tab R | Tab F | TDR |
|---|---|---|---|---|---|---|---|
| TabCNN, makale (Wiggins & Kim, 2019) | 0.900 | 0.764 | 0.826 | 0.809 | 0.696 | 0.748 | 0.899 |
| TabCNN, bizim PyTorch kopyamız | 0.906 ± .015 | 0.758 ± .037 | 0.824 ± .021 | 0.813 ± .026 | 0.690 ± .054 | 0.746 ± .042 | 0.898 ± .031 |

Fark her metrikte 0.01'in altında, yani reimplementasyon makaleyi yeniden üretiyor.

Fold başına tab F1 (test oyuncusu): 0 → 0.658, 1 → 0.789, 2 → 0.763, 3 → 0.749, 4 → 0.770, 5 → 0.747.
Oyuncu 0 belirgin şekilde daha zor; oyuncuya göre bölmenin neden gerekli olduğunu gösteriyor.

Nota seviyesi (mir_eval, 50 ms onset toleransı, kayıt başına ortalama):
pitch F1 0.652 ± .043, tab F1 0.590 ± .046. Frame F1'den çok daha düşük, çünkü
frame'ler tek tek karar verildiği için notalar parçalanıyor (titreme). Onset head'in
(proposal, adım 3) çözmesi beklenen sorun tam olarak bu.
