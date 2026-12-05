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
pitch F1 0.647 ± .041, tab F1 0.581 ± .045. Frame F1'den çok daha düşük, çünkü
frame'ler tek tek karar verildiği için notalar parçalanıyor (titreme). Onset head'in
(proposal, adım 3) çözmesi beklenen sorun tam olarak bu.

(Not: referans notalar artık GT onsetleriyle bölünüyor, böylece tekrarlanan notalar
JAMS'teki gibi ayrı sayılıyor. Eski sayılar 0.652 / 0.590 idi; frame metrikleri değişmedi.
Yeniden değerlendirme: `python scripts/eval_predictions.py runs/tabcnn/20261130-174830`.)

## CRNN ve ablation'lar (6 fold, aynı oyuncu bölmesi)

`python scripts/train_crnn.py` · log1p CQT · 200 frame'lik segmentler · batch 16 ·
epoch başına 500 adım · Adam 1e-3 · early stopping (eğitim kayıtlarının 1/10'u doğrulama,
sabır 6). Fold başına ~8–10 dk, toplam ~50 dk.
Ham sayılar: [crnn.json](crnn.json), [crnn_no_onset.json](crnn_no_onset.json),
[crnn_cnn_only.json](crnn_cnn_only.json), [basic_pitch.json](basic_pitch.json).

6 fold ortalaması (± std). Nota metrikleri onset head'i olan modellerde tahmin edilen
onsetlerle bölünür.

| Model | Pitch F | Tab P | Tab R | Tab F | TDR | Nota pitch F | Nota tab F |
|---|---|---|---|---|---|---|---|
| TabCNN (baseline) | 0.824 ± .021 | 0.813 | 0.690 | 0.746 ± .042 | 0.898 | 0.647 ± .041 | 0.581 ± .045 |
| Basic Pitch (yalnız perde)* | 0.821 ± .012 | – | – | – | – | 0.769 ± .029 | – |
| **CRNN (tam)** | 0.840 ± .019 | 0.791 | 0.760 | 0.775 ± .043 | 0.917 | **0.724 ± .050** | **0.666 ± .058** |
| CRNN, onset head yok | 0.838 ± .020 | 0.795 | 0.763 | 0.778 ± .037 | 0.924 | 0.699 ± .058 | 0.641 ± .058 |
| CRNN, RNN yok (CNN + MLP) | 0.854 ± .018 | 0.786 | 0.766 | 0.776 ± .035 | 0.901 | 0.647 ± .048 | 0.590 ± .047 |

\* Basic Pitch hazır modeldir ve eğitim verisinde GuitarSet de vardır; sayıları
iyimserdir ve test oyuncusunu görmüş olabilir. Tel/perde üretmediği için yalnız perde
metrikleri var.

Fold başına tab F1 (CRNN): 0 → 0.682, 1 → 0.816, 2 → 0.792, 3 → 0.774, 4 → 0.799, 5 → 0.784.

Gözlemler:
- CRNN, TabCNN'i bütün fold'larda geçiyor: tab F +0.029, TDR +0.019, nota tab F +0.085.
  Kazancın çoğu recall'dan geliyor (0.690 → 0.760).
- **Frame seviyesinde** üç CRNN varyantı birbirine çok yakın (tab F 0.775–0.778, fark
  std'nin çok altında). Frame metriği zamansal tutarlılığı ölçmediği için bu beklenen bir şey.
- **Nota seviyesinde** farklar net: RNN'i çıkarmak nota tab F'yi 0.666 → 0.590'a düşürüyor
  (−0.076), onset head'i çıkarmak 0.641'e (−0.025). Yani BiGRU notaların parçalanmasını
  büyük ölçüde engelliyor, onset head de tekrarlanan notaları ayırmaya yardım ediyor.
- RNN'siz model frame pitch F'de biraz daha yüksek ama TDR'si en düşük (0.901): bağlam
  olmadan doğru teli seçmek zorlaşıyor. Tel seçimini daha da iyileştirmek playability
  loss ve Viterbi el hareketi çözümlemesinin (proposal'daki sonraki adımlar) hedefi.
