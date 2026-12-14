# Gerçek telefon testi: hoparlörden yeniden kayıt

Ekipte gitar çalan biri olmadığı için proposal'daki "kendi telefonumuzla canlı kayıt"
yerine bu yöntemi kullanıyoruz. GuitarSet kayıtları hoparlörden çalınıyor ve telefonla
yeniden kaydediliyor. Ses gerçek bir odadan ve gerçek bir telefon mikrofonundan
geçiyor; doğru tab GuitarSet etiketlerinden geliyor.

Sınırlama: kayıttaki ses canlı gitar değil, hoparlörden çıkan gitar sesi (hoparlör
sesi biraz renklendirir). Rapor bunu açıkça belirtir.

## Çalınacak dosya

`data/phone_real/playlist.wav` (4.4 dakika). Oluşturmak için:
`python scripts/make_rerecord_playlist.py`.

İçinde 12 parça var, her oyuncudan 2 tane (biri akor/comp, biri solo), her parça 20
saniye. Başta ve sonda birer "bip" sesi var; kaydı orijinale hizalamak için kullanılıyor.

## Gerekenler

- Dosyayı çalacak bir cihaz: bilgisayar hoparlörü ya da Bluetooth hoparlör.
- Kaydedecek telefon. Kayıt yapan telefon, dosyayı çalan cihaz olmamalı.

## İki kayıt

| Dosya adı | Nasıl |
|---|---|
| `yakin` | Sessiz oda. Telefon hoparlöre yaklaşık 50 cm uzakta, mikrofonu hoparlöre dönük. |
| `uzak` | Aynı oda. Telefon hoparlörden yaklaşık 3 metre uzakta. Arkada hafif bir ses olsun (açık TV, fan ya da konuşma; müzik olmasın). |

## Her kayıtta

1. Hoparlörün sesini rahat dinlenecek bir seviyeye getir. Bağırtan ya da cızırtılı
   olmasın.
2. Telefonda kaydı başlat (iPhone: Ses Kayıtları, Android: Ses Kaydedici).
3. Bilgisayarda `playlist.wav`'ı baştan çal. Kayıt sırasında sesi değiştirme.
4. Dosya bitince (son bipten sonra) kaydı durdur.

Ortada bir şey olursa (ör. bildirim sesi) sorun değil; ama dosya yarıda kesilirse
baştan kaydet.

## Gönderme

Dosyaları `yakin` ve `uzak` diye adlandır. **Orijinal dosya olarak** (kablo, Google
Drive ya da e-posta eki) bilgisayara aktar ve şu klasöre koy:

```
data/phone_real/raw/
```

WhatsApp ile gönderme, sesi sıkıştırıyor.
