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

## Şarkıdan gitarı ayırma (isteğe bağlı ek)

Model tek gitar kaydıyla eğitildi; vokal/davul/bas olan bir şarkıda doğrudan kullanılırsa
diğer sesleri de gitar notası sanar. Önce Demucs (`htdemucs_6s`) ile gitar ayrılabilir:

```
python scripts/separate_guitar.py sarki.mp3      # -> sarki.guitar.wav
python scripts/transcribe.py sarki.guitar.wav
```

Demucs ana ortama kurulmaz, `.venv-demucs/` klasörüne ayrı kurulur (komut script'in başında).
Kontrollü test (GuitarSet gitarı + sentetik davul, bas, vokal; 3 parça, o oyuncuyu görmemiş
fold modeli), tab F1:

| Parça | Sadece gitar | Karışık şarkı | Demucs ile ayrılmış gitar |
|---|---|---|---|
| Jazz1-130-D comp | 0.92 | 0.39 | 0.73 |
| Rock1-90-C# comp | 0.87 | 0.53 | 0.84 |
| Funk2-108-Eb solo | 0.91 | 0.35 | 0.87 |

Ayırma kaybın çoğunu geri kazandırıyor. Ama eşlik sentetik olduğu için Demucs'a kolay
bir durum; gerçek şarkılarda (başka gitarlar, piyano, yankı) sonuç daha kötü olacaktır.

### Şarkı karışımıyla eğitim (deneme)

Modelin şarkı içindeki gitarı doğrudan bulması için ayrıca bir model eğitildi
(`models/crnn_play5_augmix`): final modelle aynı ayarlar, ama eğitim kopyalarının %70'ine
MUSDB18'in gerçek davul, bas ve vokal kanalları eklendi (gitar/eşlik oranı −3..+12 dB).
Etiketler yine sadece gitarın tabı. Eşlik verisi: SiSEC18-MUS 7 sn örnekleri (CC-BY-4.0,
[zenodo 3270814](https://zenodo.org/records/3270814)).

```
python scripts/prepare_musdb.py                          # zip açıldıktan sonra
python scripts/make_augmented.py --mode train_mix --copies 2
python scripts/train_crnn.py --play-weight 5 --aug 0.5 --aug-dir data/processed_aug_mix --name crnn_play5_augmix
python scripts/eval_mix.py --out results/mix.json
```

Test: 360 GuitarSet kaydının her birine MUSDB **test** şarkılarından davul + bas + vokal
eklendi (eğitimde hiç duyulmamış eşlikler). Her kayıt kendi oyuncusunu görmemiş fold modeliyle
ölçüldü. Tab F1 ([results/mix.json](results/mix.json)):

| Koşul | Final model | Şarkı karışımıyla eğitilen |
|---|---|---|
| Temiz gitar kaydı | **0.775** | 0.765 |
| Şarkı, gitar eşlikten 6 dB yüksek | 0.603 | **0.700** |
| ↳ önce Demucs ile ayrılırsa | **0.745** | 0.739 |
| Şarkı, gitar ve eşlik eşit seviyede | 0.460 | **0.630** |
| ↳ önce Demucs ile ayrılırsa | 0.722 | 0.722 |

- Demucs olmadan karışımla eğitilen model şarkılarda çok daha iyi (+0.10 / +0.17).
- Demucs ile ayrılınca iki model aynı seviyede. En iyi sonuç hâlâ Demucs + final model.
- Temiz kayıtta 0.010 düşüş var; bu, fold'lar arası sapmanın (±0.03) içinde. Telefon
  simülasyonunda da fark yok (0.701 → 0.698).
- Bu yüzden final model değişmedi. Karışım modeli, Demucs'un kurulamadığı ya da yavaş kaldığı
  durumlar için bir seçenek.
- Sınır: test karışımları yapay (aynı tempoda çalmayan, rastgele eklenmiş eşlik). Gerçek bir
  şarkıda başka gitarlar ve piyano da olur; bu durum ölçülmedi.

## Web demo

```
python demo/app.py
```

Tarayıcıda http://127.0.0.1:7860 açın (sadece bu bilgisayardan erişilir). Kayıt yükleyin ya da
"Örnek kayıtla dene"ye basın: nota + tab çizilir, "Tabı çal" ile modelin bulduğu notalar
çalınır, orijinal kayıtla karşılaştırılabilir, MusicXML ve metin tab indirilebilir.
Tab varsayılan olarak gitaristin okuyacağı sade biçimde yazılır: ritim 8'lik vuruşlara
yuvarlanır, kısa esler yazılmaz, yarım ölçü başına akor adı (majör/minör) eklenir.
Akor adları GuitarSet'te pop/rock/şarkıcı-söz yazarı kayıtlarında %73–78, caz/bossa/funk'ta
%49–55 doğru (karmaşık akorlar iki şablona sığmıyor). "Ayrıntılı ritim" kutusu eski 16'lık
yazımı verir (komut satırında `--detailed`). Model ve notalar iki biçimde de aynıdır.
Ölçü (4/4 ya da 3/4) varsayılan olarak otomatik tahmin edilir: bas vurgusu ve akor
değişimlerinin 3 mü 4 vuruşta mı tekrar ettiğine bakılır. Emin değilse 4/4 seçilir; GuitarSet'in
4/4 kayıtlarının %97'si 4/4 kalır, denenen 11 gerçek kayıttan tek 3/4 olanı doğru bulundu.
Yanlışsa demoda "Ölçü" kutusundan (komut satırında `--beats 3`/`4`) elle seçilebilir. Ölçü
çizgileri bas notaları ölçü başına denk gelecek şekilde kaydırılır.
m4a gibi biçimler için ffmpeg gerekir. Nota çizimi ve çalma için alphaTab (CDN) kullanılır,
bu yüzden sayfa internet bağlantısı ister.

Deney sonuçları: [results/README.md](results/README.md).
