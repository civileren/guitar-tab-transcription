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

## Playability loss (proposal, katkı 1)

`python scripts/train_crnn.py --play-weight 5 --name crnn_play5` · kod: [src/models/losses.py](../src/models/losses.py).
Bir frame'de iki telde basılı perdeler 4'ten fazla perde ayrıksa (bir el 5 perdeyi kapsar)
beklenen aşım kadar ceza; açık teller ceza almaz. Ağırlık fold 5'in **doğrulama** setinde
denendi (0 / 1 / 5). 1 ve 5 doğrulamada eşit çıktı (tab F 0.793 / 0.792), bu yüzden ikisi
de 6 fold'da eğitildi. Ham sayılar: [crnn_play1.json](crnn_play1.json), [crnn_play5.json](crnn_play5.json).

Çalınabilirlik ölçüleri ([src/eval/playability.py](../src/eval/playability.py)):
- **El açıklığı içinde**: en az iki basılı perdesi olan frame'lerden, perde farkı ≤ 4 olanların oranı.
- **El hareketi**: el pozisyonunun (basılı en düşük perde) saniyede ortalama kayması, perde/sn.
  İnsan tablarına ne kadar yakınsa o kadar iyi; çok yüksek değer titreyen çıktı demek.

| Model | Tab F | TDR | Nota tab F | El açıklığı içinde | El hareketi (perde/sn) |
|---|---|---|---|---|---|
| GuitarSet insan tabları (referans) | – | – | – | 0.967 | 3.68 |
| TabCNN | 0.746 ± .042 | 0.898 | 0.581 | 0.885 ± .027 | 6.72 |
| CRNN, RNN yok | 0.776 ± .035 | 0.901 | 0.590 | 0.860 ± .059 | 7.67 |
| CRNN, onset head yok | 0.778 ± .037 | 0.924 | 0.641 | 0.882 ± .050 | 3.91 |
| CRNN | 0.775 ± .043 | 0.917 | 0.666 | 0.892 ± .026 | 4.05 |
| CRNN + playability loss (w=1) | 0.766 ± .047 | 0.915 | 0.656 | 0.944 ± .019 | 3.85 |
| **CRNN + playability loss (w=5)** | **0.777 ± .031** | **0.937** | **0.670** | **0.971 ± .011** | **3.70** |

Gözlemler:
- w=5 ile çalınamaz akor oranı %10.8'den %2.9'a iniyor; insan tablarıyla (%3.3) aynı
  seviyeye geliyor. El hareketi de insan tablarına neredeyse eşit (3.70 / 3.68).
- Doğruluk düşmüyor: tab F aynı (0.777 / 0.775), TDR +0.020, tab precision 0.791 → 0.805.
  Ceza ağı perdeyi değil **teli** değiştirmeye itiyor; yani doğru perdeyi daha doğru
  pozisyonda buluyor. Fold'lar arası std de küçülüyor (0.043 → 0.031).
- w=1 daha gürültülü (fold 3'te 0.715). Tek seed ile eğitildiği için ±0.01'lik farklar
  anlamlı sayılmamalı; kesin sonuç için birkaç seed gerekir.
- RNN'siz model hem en az çalınabilir hem en çok titreyen model: bağlam olmadan her frame
  ayrı karar veriyor.

## El hareketi dikkate alan Viterbi çözümleme (proposal, katkı 2)

`python scripts/decode_viterbi.py runs/<model>/<zaman>` · kod: [src/decode/viterbi.py](../src/decode/viterbi.py).
Çalınan perdeler argmax'tan alınır; bunların hangi telde çalınacağı bütün kayıt boyunca
dinamik programlamayla seçilir. Skor = ağın log-olasılığı − λ · |el pozisyonu farkı|.
λ = 0 argmax ile birebir aynıdır (kontrol edildi). λ, 6 fold'un **doğrulama** kayıtlarında
tab F'ye göre seçildi ({0, 1, 2, 5, 10, 20, 50}). Ham sayılar: `*_viterbi.json`.

| Model | Çözümleme | Tab F | TDR | Nota tab F | El açıklığı içinde | El hareketi (perde/sn) |
|---|---|---|---|---|---|---|
| CRNN, RNN yok | argmax | 0.776 | 0.901 | 0.590 | 0.860 | 7.67 |
| CRNN, RNN yok | Viterbi (λ=1) | 0.776 | 0.902 | 0.597 | 0.859 | **6.28** |
| CRNN | argmax = Viterbi (seçilen λ=0) | 0.775 | 0.917 | 0.666 | 0.892 | 4.05 |
| CRNN + playability loss | argmax | 0.777 | 0.937 | 0.670 | 0.971 | 3.70 |
| CRNN + playability loss | Viterbi (λ=1) | 0.777 | 0.937 | 0.670 | 0.971 | 3.62 |
| GuitarSet insan tabları | – | – | – | – | 0.967 | 3.68 |

Doğrulamada λ'nın etkisi (CRNN + playability loss, 6 fold ortalaması):

| λ | 0 | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Tab F | 0.797 | 0.797 | 0.797 | 0.797 | 0.797 | 0.797 | 0.794 |
| Nota tab F | 0.613 | 0.613 | 0.613 | 0.613 | 0.611 | 0.608 | 0.601 |
| El hareketi | 2.93 | 2.90 | 2.86 | 2.79 | 2.70 | 2.58 | 2.39 |

Gözlemler (olumsuz sonuç, dürüstçe):
- Viterbi **doğruluğu artırmıyor**. El hareketini azaltıyor, ama λ büyüdükçe tab F ve nota
  tab F hafifçe düşüyor; doğrulamada seçilen λ küçük kalıyor (0 veya 1).
- Sebep: ağ çok emin (doğru aday ile ikinci aday arasındaki log-olasılık farkı medyanda
  ~13–17), ve BiGRU zaten zamansal tutarlılık sağlıyor. Viterbi'nin düzelteceği zıplama
  pek kalmıyor.
- Bağlamı olmayan modelde (RNN yok) etkisi belirgin: el hareketi %18 azalıyor (7.67 → 6.28),
  nota tab F +0.007. Yani yöntem çalışıyor, ama BiGRU + playability loss aynı işi zaten
  büyük ölçüde yapıyor.
- Zamansal tutarlılık için en büyük katkı RNN'den (el hareketi 7.67 → 4.05), çalınabilirlik
  için en büyük katkı playability loss'tan geliyor (el açıklığı 0.892 → 0.971).
- Viterbi'nin daha faydalı olabileceği yerler: ağın daha az emin olduğu kayıtlar (ör.
  telefon kayıtları, proposal'daki robustness testi) ve emission'ların sıcaklıkla
  yumuşatılması. İkisi de sonraki adımlarda denenebilir.

## Augmentation ve simüle telefon koşulu (proposal: robustness)

Augmentation ([src/data/augment.py](../src/data/augment.py)), ses dalgası üzerinde ve CQT'den önce:
oda yankısı (%50 olasılık, RT60 0.2–1.0 sn), telefon mikrofonu (%50; bant 100–400 Hz ile
3–9 kHz arası, hafif doyma), renkli gürültü (%70; beyaz/pembe/kahverengi, SNR 10–35 dB) ve
ses seviyesi (×0.1–1). Her eğitim kaydının 2 augment edilmiş kopyası bir kere hesaplanır
(`python scripts/make_augmented.py --mode train`); eğitim örneklerinin yarısı bunlardan gelir.
Doğrulama ve temiz test hiç augment edilmez.

**Telefon koşulu (simüle)**: aynı test kayıtları, sabit bozulma: RT60 0.6 sn yankı,
200–5000 Hz bant + doyma, pembe gürültü 15 dB SNR, kısık ses (`--mode phone`,
`python scripts/eval_phone.py`). Ham sayılar: `*_phone.json`, [crnn_play5_aug.json](crnn_play5_aug.json).

| Model | Koşul | Pitch F | Tab F | TDR | Nota tab F | El açıklığı içinde | El hareketi |
|---|---|---|---|---|---|---|---|
| TabCNN | temiz | 0.824 | 0.746 | 0.898 | 0.581 | 0.885 | 6.72 |
| TabCNN | telefon | 0.618 | 0.530 | 0.848 | 0.420 | 0.928 | 7.40 |
| CRNN | temiz | 0.840 | 0.775 | 0.917 | 0.666 | 0.892 | 4.05 |
| CRNN | telefon | 0.704 | 0.569 | 0.796 | 0.484 | 0.832 | 4.73 |
| CRNN + playability loss | temiz | 0.827 | 0.777 | 0.937 | 0.670 | 0.971 | 3.70 |
| CRNN + playability loss | telefon | 0.671 | 0.556 | 0.822 | 0.475 | 0.954 | 3.86 |
| **CRNN + playability loss + augmentation** | temiz | 0.829 | 0.775 ± .041 | 0.932 | 0.672 | 0.978 | 3.62 |
| **CRNN + playability loss + augmentation** | telefon | **0.780** | **0.701 ± .041** | **0.896** | **0.586** | **0.981** | **3.65** |

Telefon koşulunda fold başına tab F (augmentation'lı): 0.617, 0.742, 0.728, 0.703, 0.693, 0.722.

Gözlemler:
- Augmentation'sız bütün modeller telefon koşulunda tab F'de 0.2'den fazla kaybediyor.
- Augmentation bu kaybın yaklaşık üçte ikisini geri kazandırıyor (0.556 → 0.701, kalan
  fark temize göre −0.074) ve temiz veride bedeli yok (0.777 → 0.775, std içinde).
- Çalınabilirlik bozuk seste de korunuyor (el açıklığı 0.981, hareket insan tablarına yakın).
  Augmentation'sız playability loss modeli de telefon koşulunda çalınabilir kalıyor (0.954);
  CRNN'de ise 0.832'ye düşüyor.
- **Önemli sınırlama:** telefon koşulu, eğitimdeki augmentation'larla aynı türden simüle
  edilmiş bozulmalardan oluşuyor (parametreler eğitim aralığının içinde). Bu yüzden 0.701
  iyimser bir tahmin. Gerçek etki için proposal'daki gibi kendi telefonlarımızla
  kaydedilmiş, elle tablanmış klipler gerekiyor.

## Seed tekrarları (3 seed × 6 fold)

CRNN, iki ablation ve playability loss modeli 3 farklı seed ile (0, 1, 2) yeniden
eğitildi. Bütün çalıştırmalar `scripts/eval_predictions.py` ile aynı metrik koduyla
değerlendirildi (onset'siz modelde `--ignore-onset`). Değerler: her seed'in 6 fold
ortalaması, sonra 3 seed'in ortalaması ± seed'ler arası std. Ham sayılar:
`seeds_summary.json`.

| Model | Tab F | TDR | Note tab F | El açıklığı ≤4 | Hareket/sn |
|---|---|---|---|---|---|
| CRNN | 0.774 ± .007 | 0.919 ± .007 | 0.659 ± .012 | 0.889 ± .003 | 3.99 ± .05 |
| Onset head'siz | 0.777 ± .001 | 0.923 ± .002 | 0.643 ± .002 | 0.886 ± .004 | 3.88 ± .03 |
| Sadece CNN (RNN'siz) | 0.775 ± .003 | 0.901 ± .002 | 0.589 ± .002 | 0.848 ± .012 | 7.66 ± .06 |
| CRNN + playability loss (w=5) | 0.774 ± .003 | **0.933 ± .004** | **0.667 ± .003** | **0.972 ± .001** | **3.71 ± .01** |

CRNN'e göre eşleştirilmiş farklar (aynı seed ve fold, n = 18; p: eşleştirilmiş t-testi):

| Karşılaştırma | Tab F | TDR | Note tab F | El açıklığı | Hareket/sn |
|---|---|---|---|---|---|
| Onset head'siz − CRNN | +0.003 (p=.30) | +0.004 (p=.22) | **−0.016 (p=.002)** | −0.003 (p=.76) | −0.11 (p=.01) |
| Sadece CNN − CRNN | +0.001 (p=.77) | **−0.018 (p<.001)** | **−0.071 (p<.001)** | **−0.041 (p=.003)** | **+3.67 (p<.001)** |
| Playability loss − CRNN | −0.001 (p=.85) | **+0.014 (p=.003)** | +0.007 (p=.20) | **+0.083 (p<.001)** | **−0.28 (p<.001)** |

Gözlemler:
- Frame düzeyinde tab F'de modeller arasında anlamlı fark yok (hepsi 0.774–0.777).
  Farklar tel seçiminde, nota düzeyinde ve çalınabilirlikte ortaya çıkıyor.
- **BiGRU (zamansal bağlam)** en sağlam katkı: çıkarılınca TDR, note tab F ve el
  açıklığı düşüyor, el hareketi neredeyse iki katına çıkıyor (18 karşılaştırmanın
  18'inde).
- **Onset head**, nota düzeyinde F'yi 0.016 artırıyor (18'in 16'sında); frame metriklerine
  etkisi yok.
- **Playability loss**, el açıklığını 0.889'dan 0.972'ye çıkarıyor (18/18) ve TDR'yi
  0.014 artırıyor (16/18); tab F'yi düşürmüyor. Note tab F'deki +0.007 anlamlı değil.
- Tek seed sonuçlarındaki küçük farklar (ör. onset'siz modelin tab F'de biraz daha iyi
  görünmesi) seed gürültüsü düzeyinde.
- Not: aynı fold'un farklı seed'leri aynı test oyuncusunu paylaştığı için 18 çift tam
  bağımsız değil; p-değerleri yaklaşık olarak okunmalı.

## Gerçek telefon testi: hoparlörden yeniden kayıt

Ekipte gitar çalan biri olmadığı için proposal'daki canlı telefon kaydı yerine
GuitarSet parçaları hoparlörden çalınıp telefonla yeniden kaydedildi
(`docs/phone_test/YENIDEN_KAYIT.md`). 12 parça × 20 sn, her oyuncudan biri comp
biri solo. Her parça, o oyuncuyu eğitimde görmemiş fold modeliyle değerlendirildi.
Kayıtlar baş/son bip ve parça başına onset korelasyonuyla hizalandı (parçalar
arası hizalama farkı ≤ 12 ms). "Temiz" satırı aynı 12 parçanın hoparlörsüz,
dijital halidir. Komut: `python scripts/eval_rerecord.py --out results/rerecord.json`.

İki koşul: **yakın** (sessiz oda, telefon hoparlöre ~50 cm) ve **uzak** (~3 m, arkada
TV/fan sesi).

| Model | Temiz tab F | Yakın tab F | Uzak tab F | Yakın TDR | Uzak TDR | Yakın note tab F | Uzak note tab F |
|---|---|---|---|---|---|---|---|
| TabCNN | 0.721 | 0.391 | 0.214 | 0.760 | 0.614 | 0.309 | 0.164 |
| CRNN | **0.796** | 0.365 | 0.186 | 0.593 | 0.399 | 0.296 | 0.109 |
| CRNN + playability loss | 0.757 | 0.402 | 0.184 | 0.697 | 0.445 | 0.283 | 0.110 |
| **CRNN + playability + augmentation** | 0.773 | **0.582** | **0.363** | **0.812** | **0.723** | **0.517** | **0.317** |
| CRNN + playability + aug + EQ eğimi | 0.729 | 0.445 | 0.332 | 0.642 | 0.669 | 0.460 | 0.284 |

Augmentation'lı model, augmentation'sız modeli 12 parçanın 11'inde, TabCNN'i 12'sinin
12'sinde geçiyor (iki koşulda da). El açıklığı bütün modellerde 0.84'ün üstünde kalıyor.

Gözlemler:
- **Gerçek zincir, simüle telefon koşulundan çok daha zor.** Simülede augmentation'lı
  model 0.701 almıştı; gerçek yakın kayıtta 0.582, uzakta 0.363. Simüle sonuç beklendiği
  gibi iyimsermiş.
- **Augmentation en büyük farkı yaratıyor:** yakın kayıtta tab F'yi 0.40'tan 0.58'e,
  uzakta 0.18'den 0.36'ya çıkarıyor.
- Augmentation'sız CRNN'ler bozuk seste **tel seçimini** de kaybediyor (TDR 0.95'ten
  0.59'a). Augmentation'lı model doğru teli büyük ölçüde koruyor (0.81). Tel bilgisi
  tını ayrıntılarında taşınıyor ve bu ayrıntılar telefon zincirinde bozuluyor.
- **Neden bu kadar düşüş:** kaydın spektrumu orijinale göre 60–120 Hz'te yaklaşık
  −19 dB (kalın tellerin temel frekansları neredeyse yok), 2–8 kHz'te +11 ila +17 dB.
  Augmentation telefon bandını alçak geçiren bir filtreyle simüle ediyordu; tizlerin
  yükseltilmesi hiç yoktu.
- **EQ eğimi denemesi (negatif sonuç).** Bu ölçüme dayanarak augmentation'a rastgele
  spektral eğim eklendi (kopyaların yarısında 100–300 Hz altı 0–24 dB kısma, 1.5–4 kHz
  üstü −6..+18 dB; `src/data/augment.py: spectral_tilt`, `make_augmented.py train_eq`,
  `train_crnn.py --aug-dir data/processed_aug_eq`). Diğer her şey final modelle aynı.
  Sonuç: GuitarSet testinde fark yok (tab F 0.771 vs 0.775, simüle telefon 0.696 vs
  0.701, `results/crnn_play5_augeq.json`), ama gerçek kayıtlarda **daha kötü**: yakın
  0.582 → 0.445, uzak 0.363 → 0.332. Parça bazında EQ'lu model yakında 12'nin 3'ünde,
  uzakta 5'inde kazanıyor. Pitch F neredeyse aynı (0.714 → 0.689); düşüş tel seçiminden
  geliyor (yakın TDR 0.812 → 0.642). Yorum: tel bilgisi harmoniklerin göreli
  dengesinde taşınıyor; eğitimde bu dengeyi rastgele bozmak modelin bu ipucunu daha az
  kullanmasına yol açıyor. Final model bu yüzden EQ'suz augmentation'lı model olarak
  kaldı. Not: EQ aralıkları test kayıtlarının spektrumuna bakılarak seçildi (hafif
  sızıntı). Buna rağmen iyileşme çıkmadı; tek deneme yapıldı, test setine göre
  ayar yapılmadı.
- **Sınırlamalar:** ses canlı gitar değil, hoparlörden çıkan gitar sesi (hoparlörün
  kendi renklendirmesi de ölçüme giriyor); tek telefon, tek oda; toplam 4 dakika ses.
