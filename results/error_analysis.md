# Hata analizi

`python scripts/error_analysis.py runs/<model>/<zaman> --name <ad>` · ham sayılar:
[error_analysis_crnn_play5_aug.json](error_analysis_crnn_play5_aug.json),
[error_analysis_tabcnn.json](error_analysis_tabcnn.json).

Karşılaştırılan modeller: **final model** (CRNN + playability loss + augmentation) ve
**TabCNN**. Her kayıt, onu eğitimde görmemiş fold modelinin tahminiyle değerlendirildi;
6 test oyuncusunun bütün frame'leri birleştirildi (817 bin referans tel-frame'i).
Tek seed sonuçlarıdır.

## 1. Hata türleri

Referanstaki her (tel, perde) için, aynı frame'de tahminde ne var?

| | Final model | TabCNN |
|---|---|---|
| Doğru (aynı tel, aynı perde) | **74.7%** | 68.2% |
| Yanlış tel (aynı ses başka telde) | 5.5% | 7.0% |
| Oktav hatası (±12 yarım ses) | 5.1% | 5.7% |
| Komşu perde (±1–2 yarım ses) | 3.1% | 1.4% |
| Kaçırılmış (hiçbiri yok) | **11.6%** | 17.7% |

Fazla (yanlış pozitif) notalar: final modelde 159 bin, TabCNN'de 130 bin.

| Fazla notanın türü | Final model | TabCNN |
|---|---|---|
| Yanlış tel | 29.0% | 50.6% |
| Oktav | 26.6% | 18.4% |
| Komşu perde | 11.9% | 4.9% |
| Tamamen fazla | 32.5% | 26.1% |

- En büyük hata kaynağı **kaçırılan notalar**. Final model bunu 17.7%'den 11.6%'ya indiriyor;
  TabCNN'e göre kazancın çoğu buradan geliyor (recall artışı).
- **Tel seçimi hatası** azalıyor (7.0% → 5.5%); fazla notalar içinde yanlış tel payı yarıya
  iniyor. Bu, playability loss ve BiGRU bağlamının etkisiyle tutarlı (TDR 0.898 → 0.932).
- Buna karşılık final model **daha fazla oktav ve komşu perde fazlası** üretiyor: daha çok
  nota "cesaretle" tahmin ediliyor, bir kısmı yanlış perdede.
- Oktav hataları çoğunlukla **aşağı yönlü** (tahmin referanstan bir oktav pes: 29.7 bin;
  bir oktav tiz: 12.7 bin).

## 2. Tel ve perde bölgesine göre doğruluk (recall)

| Tel | E (kalın) | A | D | G | B | e (ince) |
|---|---|---|---|---|---|---|
| Nota (frame) | 81 bin | 131 bin | 177 bin | 188 bin | 161 bin | 81 bin |
| Final model | 0.737 | 0.796 | 0.781 | 0.768 | 0.731 | **0.590** |
| TabCNN | 0.713 | 0.774 | 0.713 | 0.693 | 0.636 | 0.499 |

| Perde | 0 (açık) | 1–4 | 5–9 | 10–14 | 15–19 |
|---|---|---|---|---|---|
| Nota (frame) | 65 bin | 308 bin | 376 bin | 67 bin | 1.7 bin |
| Final model | 0.714 | 0.786 | 0.758 | 0.560 | **0.036** |
| TabCNN | 0.658 | 0.715 | 0.700 | 0.465 | 0.015 |

- **İnce mi teli en zayıf tel** (0.590). Bu teldeki hataların %40'ı oktav aşağı (model yüksek
  notayı bir oktav pes duyuyor), %40'ı kaçırılmış, %11'i B teline kaymış.
- **Kalın mi telinde** hataların %25'i oktav yukarı: kalın tel güçlü ikinci harmonik
  ürettiği için model sesi bir oktav tizde duyuyor.
- **Yüksek perdeler** (10+) zayıf, 15–19 neredeyse hiç bulunamıyor. Bu bölgede eğitim
  verisi çok az (bütün notaların %0.2'si). Veri dengesizliği sorunu: daha fazla veri
  (ör. SynthTab ön-eğitimi) ya da sınıf ağırlıklı kayıp denenebilir.

## 3. Gruplar

Tab F (frame seviyesi):

| Grup | Final model | TabCNN | Kayıt |
|---|---|---|---|
| Oyuncu 00 | **0.689** | 0.658 | 60 |
| Oyuncu 01 | 0.820 | 0.789 | 60 |
| Oyuncu 02 | 0.795 | 0.763 | 60 |
| Oyuncu 03 | 0.778 | 0.749 | 60 |
| Oyuncu 04 | 0.791 | 0.770 | 60 |
| Oyuncu 05 | 0.776 | 0.747 | 60 |
| Bossa Nova | 0.787 | 0.753 | 72 |
| **Funk** | **0.705** | 0.678 | 72 |
| Jazz | 0.743 | 0.702 | 72 |
| Rock | 0.789 | 0.765 | 72 |
| Singer-Songwriter | 0.794 | 0.768 | 72 |
| comp (eşlik) | 0.762 | 0.745 | 180 |
| solo | 0.791 | 0.728 | 180 |

Aynı anda çalan nota sayısına göre:

| Eşzamanlı nota | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|
| Frame | 185 bin | 55 bin | 52 bin | 83 bin |
| Final model | 0.816 | **0.673** | 0.749 | 0.802 |
| TabCNN | 0.748 | 0.646 | 0.729 | 0.783 |

- **Oyuncu 00** her iki modelde de belirgin şekilde en zor oyuncu. Hata oyuncuya özgü
  (çalım tarzı ya da kayıt koşulu), modele değil; oyuncuya göre bölmenin neden gerekli
  olduğunu gösteriyor.
- **Funk** en zor tarz (kısa, susturulmuş, ritmik notalar), sonra Jazz (zengin akorlar,
  yüksek pozisyonlar).
- Final modelin TabCNN'e göre en büyük kazancı **solo** kayıtlarda (0.728 → 0.791; TDR
  0.862 → 0.922). Tek sesli melodide doğru teli seçmek için bağlam gerekiyor; BiGRU bunu sağlıyor.
- **İki notalı frame'ler** beklenenden zor (0.673; tek nota 0.816, 4+ nota 0.802). Bunlar
  çoğunlukla geçiş anları: bir nota biterken diğeri başlıyor ya da melodide çift ses.
  Nota sınırlarındaki zamanlama hataları burada toplanıyor.

## 4. Nota süresine göre

Referans notanın frame'lerinin en az yarısında doğru (tel, perde) tahmin edildiyse nota "bulundu".

| Süre | < 100 ms | 100–250 ms | 250–500 ms | > 500 ms |
|---|---|---|---|---|
| Nota | 4.1 bin | 31.1 bin | 19.1 bin | 8.2 bin |
| Final model | **0.601** | 0.738 | 0.797 | 0.805 |
| TabCNN | 0.541 | 0.680 | 0.751 | 0.739 |

- Kısa notalar (< 100 ms, hızlı pasajlar ve süslemeler) en çok kaçırılanlar.

## Özet: geliştirme fırsatları

1. **Oktav hataları** (ince mi telinde pes, kalın mi telinde tiz): harmonik yapısını daha iyi
   ayıran girdi (ör. harmonik CQT / HCQT) ya da oktav karışıklığını cezalandıran kayıp.
2. **Yüksek perdeler ve ince mi teli**: veri az; sentetik veri (SynthTab) ya da sınıf ağırlıkları.
3. **Kısa notalar ve nota geçişleri**: daha ince zaman çözünürlüğü (hop 512 = 23 ms) ya da
   onset bilgisini tab kararına daha doğrudan bağlamak.
4. **Oyuncu 00 ve Funk**: genellemenin zayıf olduğu yerler; denediğimiz modellerin hiçbiri
   (TabCNN 0.658, CRNN 0.682, + playability 0.710, + augmentation 0.689) bu farkı kapatmıyor.
