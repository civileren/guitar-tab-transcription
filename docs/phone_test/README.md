# Gerçek telefon testi: kayıt rehberi

Proposal'da modeli kendi telefonumuzla kaydettiğimiz kliplerde de test edeceğimizi
yazdık. Simüle telefon testinin sonucu (tab F 0.701) iyimser bir tahmin; gerçek
düşüşü bu kayıtlarla ölçeceğiz.

Elle tab yazmak zor ve hataya açık. O yüzden tersinden gidiyoruz: aşağıdaki 5 kısa
alıştırmanın tabı önceden belli, sen onları metronomla çalıyorsun. Doğru cevap
çaldığın tabın kendisi. Kayıttaki başlangıç anını ve küçük tempo kaymalarını
değerlendirmede ben hizalayacağım.

Toplam iş: 5 alıştırma × 2 koşul = **10 kayıt**, her biri 15–35 saniye. Prova dahil
yaklaşık 45 dakika.

## Hazırlık

1. **Akort:** Standart akort (Mi La Re Sol Si Mi, A = 440 Hz). Telefona bir akort
   uygulaması kur (ör. GuitarTuna, Pano Tuner) ve kayıtlara başlamadan önce akort et.
   Kapo takma.
2. **Metronom:** Telefonun ya da başka bir cihazın metronomunu **tek kulaklıkla**
   dinle. Metronom sesi kayda girmesin; girerse model tıklamaları nota sanabilir.
   Kulaklık yoksa metronomun ışıklı/görsel modunu kullan.
3. **Kayıt uygulaması:** Telefonun kendi ses kaydedicisi yeterli (iPhone: Ses
   Kayıtları, Android: Ses Kaydedici). Ayarlarda "yüksek kalite" ya da "kayıpsız"
   seçeneği varsa onu seç.
4. **Tabları dinle:** Her alıştırmanın `.musicxml` dosyası bu klasörde. MuseScore'da
   açıp nasıl duyulması gerektiğini dinleyebilirsin.

## Kayıt koşulları

Her alıştırmayı iki kez kaydet:

| Koşul | Dosya adı eki | Nasıl |
|---|---|---|
| Yakın | `_yakin` | Sessiz oda. Telefon masada ya da sehpada, gitarın ses deliğine yaklaşık 50 cm uzakta, mikrofonu gitara dönük. |
| Uzak | `_uzak` | Aynı oda. Telefon yaklaşık 2 metre uzakta. Arkada hafif bir ses olsun: açık bir TV, fan ya da konuşma sesi (müzik olmasın). |

## Her kayıtta

1. Kaydı başlat.
2. **En az 2 saniye sessiz bekle.** Gitara dokunma.
3. Metronomla 4 vuruş say, tabı baştan sona çal.
4. Son notayı çınlamaya bırak. Ses kesilince 2 saniye daha bekle, kaydı durdur.

Hata yaparsan baştan kaydet. Küçük tempo kaymaları sorun değil, ama nota atlamak ya da
yanlış perdeye basmak doğru cevabı bozar. Tabda yazandan başka tel ya da perdeyle
çalma: amacımız modelin **doğru teli** bulup bulamadığını ölçmek. Akorları pena ya da
parmakla tek seferde aşağı vurarak çal. Arpejde parmakla tek tek çal ve notaları
susturma.

## Dosya adları ve gönderme

Dosyaları şu adlarla kaydet (uzantı telefonun verdiği gibi kalabilir, ör. `.m4a`):

```
01_akorlar_yakin    01_akorlar_uzak
02_gam_yakin        02_gam_uzak
03_pentatonik_yakin 03_pentatonik_uzak
04_arpej_yakin      04_arpej_uzak
05_power_yakin      05_power_uzak
```

Bilgisayara **orijinal dosya olarak** aktar: USB kablo, Google Drive ya da e-posta eki.
WhatsApp ile gönderme, sesi sıkıştırıyor. Dosyaları şu klasöre koy:

```
data/phone_real/raw/
```

Bu klasör `.gitignore`'da olacak; kayıtlar GitHub'a yüklenmez.

İstersen bir de **serbest kayıt** yap: bildiğin herhangi bir parçadan 20–30 saniye
(`99_serbest.m4a`). Bunun doğru cevabı olmadığı için puanlanmaz, ama demo videosunda
kullanırız.

## Alıştırmalar

Tabda en üst çizgi ince Mi (e), en alt kalın Mi (E). Sayılar perde numarası, 0 boş
tel. Her sütun bir sekizlik; üstteki `1 + 2 + 3 + 4 +` vuruş sayımı.

| # | Alıştırma | Tempo | Süre | Neyi test ediyor |
|---|---|---|---|---|
| 1 | Açık akorlar (Sol, Do, Re, Mi minör), 2 tur | 60 BPM | 32 sn | Çok sesli akorlar |
| 2 | Do majör gam, 1. pozisyon | 80 BPM | 12 sn | Tek nota, boş teller |
| 3 | La minör pentatonik, 5. pozisyon | 80 BPM | 18 sn | Doğru pozisyon seçimi (aynı notalar 1. pozisyonda da çalınabilir) |
| 4 | Parmakla arpej (La minör, Do, Sol, Mi minör), 2 tur | 70 BPM | 27 sn | Üst üste çınlayan notalar |
| 5 | Power chord riff, 2 tur | 90 BPM | 11 sn | İki notalı sesler (hata analizinde en zor durum) |

### Açık akorlar (Sol, Do, Re, Mi minör), 2 tur  (60 BPM, 4/4, her sütun bir sekizlik)

```
  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|3-----------------------|0-----------------------|
B|0-----------------------|1-----------------------|
G|0-----------------------|0-----------------------|
D|0-----------------------|2-----------------------|
A|2-----------------------|3-----------------------|
E|3-----------------------|------------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|2-----------------------|0-----------------------|
B|3-----------------------|0-----------------------|
G|2-----------------------|0-----------------------|
D|0-----------------------|2-----------------------|
A|------------------------|2-----------------------|
E|------------------------|0-----------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|3-----------------------|0-----------------------|
B|0-----------------------|1-----------------------|
G|0-----------------------|0-----------------------|
D|0-----------------------|2-----------------------|
A|2-----------------------|3-----------------------|
E|3-----------------------|------------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|2-----------------------|0-----------------------|
B|3-----------------------|0-----------------------|
G|2-----------------------|0-----------------------|
D|0-----------------------|2-----------------------|
A|------------------------|2-----------------------|
E|------------------------|0-----------------------|
```

### Do majör gam, 1. pozisyon  (80 BPM, 4/4, her sütun bir sekizlik)

```
  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------------------|------------------------|
B|------------------------|------------0-----1-----|
G|------------------------|0-----2-----------------|
D|------0-----2-----3-----|------------------------|
A|3-----------------------|------------------------|
E|------------------------|------------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------------------|------------------------|
B|0-----------------------|------------------------|
G|------2-----0-----------|------------------------|
D|------------------3-----|2-----0-----------------|
A|------------------------|------------3-----------|
E|------------------------|------------------------|
```

### La minör pentatonik, 5. pozisyon  (80 BPM, 4/4, her sütun bir sekizlik)

```
  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------------------|------------------------|
B|------------------------|------------------------|
G|------------------------|------------5-----7-----|
D|------------------------|5-----7-----------------|
A|------------5-----7-----|------------------------|
E|5-----8-----------------|------------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------5-----8-----|5-----------------------|
B|5-----8-----------------|------8-----5-----------|
G|------------------------|------------------7-----|
D|------------------------|------------------------|
A|------------------------|------------------------|
E|------------------------|------------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------------------|------------------------|
B|------------------------|------------------------|
G|5-----------------------|------------------------|
D|------7-----5-----------|------------------------|
A|------------------7-----|5-----------------------|
E|------------------------|------8-----5-----------|
```

### Parmakla arpej (La minör, Do, Sol, Mi minör), 2 tur  (70 BPM, 4/4, her sütun bir sekizlik)

```
  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------0-----------|------------0-----------|
B|---------1-----1--------|---------1-----1--------|
G|------2-----------2-----|------0-----------0-----|
D|---2-----------------2--|---2-----------------2--|
A|0-----------------------|3-----------------------|
E|------------------------|------------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------3-----------|------------0-----------|
B|---------0-----0--------|---------0-----0--------|
G|------0-----------0-----|------0-----------0-----|
D|---0-----------------0--|---2-----------------2--|
A|------------------------|------------------------|
E|3-----------------------|0-----------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------0-----------|------------0-----------|
B|---------1-----1--------|---------1-----1--------|
G|------2-----------2-----|------0-----------0-----|
D|---2-----------------2--|---2-----------------2--|
A|0-----------------------|3-----------------------|
E|------------------------|------------------------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------3-----------|------------0-----------|
B|---------0-----0--------|---------0-----0--------|
G|------0-----------0-----|------0-----------0-----|
D|---0-----------------0--|---2-----------------2--|
A|------------------------|------------------------|
E|3-----------------------|0-----------------------|
```

### Power chord riff, 2 tur  (90 BPM, 4/4, her sütun bir sekizlik)

```
  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------------------|------------------------|
B|------------------------|------------------------|
G|------------------------|------------------------|
D|------------------------|5-----------------------|
A|2-----2-----5-----7-----|3-----7-----5-----------|
E|0-----0-----3-----5-----|------5-----3-----------|

  1  +  2  +  3  +  4  +   1  +  2  +  3  +  4  +  
e|------------------------|------------------------|
B|------------------------|------------------------|
G|------------------------|------------------------|
D|------------------------|5-----------------------|
A|2-----2-----5-----7-----|3-----7-----5-----------|
E|0-----0-----3-----5-----|------5-----3-----------|
```

