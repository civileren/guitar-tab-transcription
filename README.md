# Polyphonic Guitar Transcription to Tablature

CENG 481 – Artificial Neural Networks
Yusuf Çağlayan (202211016) · Eren Civil (202111081)

## Proje Tanımı

Bu proje, polifonik gitar kayıtlarını otomatik olarak tablatüre dönüştüren bir sistem geliştirmeyi amaçlamaktadır. Ses kaydı Constant-Q Transform (CQT) ile zaman-frekans temsiline çevrilir ve bir CRNN (Convolutional Recurrent Neural Network) modeli, her zaman diliminde hangi telde hangi perdenin çalındığını tahmin eder.

Standart nota transkripsiyonundan farklı olarak gitarda aynı nota birden fazla tel ve perde kombinasyonuyla çalınabilir. Bu nedenle sistem, tel/perde atamasında çalınabilirliği (playability) de göz önünde bulundurarak gerçekçi ve elle çalınabilir tablatürler üretmeyi hedefler. Model, GuitarSet veri seti üzerinde eğitilip değerlendirilmektedir.

## Veri hazırlama

```powershell
python scripts/download_guitarset.py   # etiketler + mikrofon kaydı
python scripts/preprocess.py           # CQT + etiketler -> data/processed/*.npz (~15 dk)
python scripts/check_labels.py         # sanity check: F1 = 1.0 çıkmalı
python scripts/check_labels.py --plot 00_BN1-129-Eb_comp   # hizalama grafiği
```

Ön işleme TabCNN ile aynıdır (`audio_mic`, 22050 Hz, hop 512, 192 bin, oktav başına 24 bin, ham CQT genliği).
Etiketler `(frame, 6)` int matristir: 0 = sessiz, k = perde k-1 (perde 0–19, 21 sınıf).
TabCNN'den tek fark: TabCNN perde 19'u yanlışlıkla sessiz sayar, biz tutuyoruz.

Dataset: `src/data/dataset.py` → `GuitarSetDataset(processed_dir, split, test_player, val_player, mode)`.
`mode="context"` TabCNN için 9 frame'lik pencere, `mode="segment"` CRNN için 200 frame'lik parça döndürür.

## Kayıttan tab çıkarma

```
python scripts/transcribe.py kayit.wav            # tempo otomatik tahmin edilir
python scripts/transcribe.py kayit.wav --bpm 90   # tempo biliniyorsa
```

Çıktılar ses dosyasının yanına yazılır:
- `kayit.musicxml`: MuseScore ile açılır (üstte nota, altta tab)
- `kayit.tab.txt`: düz metin tab

Model: `models/crnn_play5_aug` (CRNN + playability loss + augmentation, 6 modelin
ortalaması). Ritim 4/4 ve 16'lık ızgaraya yuvarlanır. Tempo tahmini bazen gerçek
tempoyu iki katı ya da yarısı bulur; bu durumda `--bpm` verin.

## Web demo

```
python demo/app.py
```

Tarayıcıda http://127.0.0.1:7860 açın (sadece bu bilgisayardan erişilir). Kayıt yükleyin ya da
"Örnek kayıtla dene"ye basın: nota + tab çizilir, "Tabı çal" ile modelin bulduğu notalar
çalınır, orijinal kayıtla karşılaştırılabilir, MusicXML ve metin tab indirilebilir.
m4a gibi biçimler için ffmpeg gerekir. Nota çizimi ve çalma için alphaTab (CDN) kullanılır,
bu yüzden sayfa internet bağlantısı ister.

Deney sonuçları: [results/README.md](results/README.md).
