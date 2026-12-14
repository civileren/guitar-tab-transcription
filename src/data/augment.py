"""Ses augmentation'ı (proposal: gürültü, oda yankısı, ses seviyesi, telefon mikrofonu).

Her şey ses dalgası üzerinde, CQT'den önce uygulanır. Uzunluk değişmez, böylece
frame'ler ve etiketler aynı kalır.

- random_augment(y, sr, rng, eq=False): eğitim için rastgele zincir. eq=True ile
  ayrıca spektral eğim (bas kısma / tiz yükseltme) eklenir; gerçek telefon
  testinde ölçülen hoparlör+telefon zincirinden esinlenildi. Her adım belli bir
  olasılıkla ve rastgele şiddetle uygulanır.
- add_accompaniment(y, bank, rng, snr_db): şarkı karışımı. GuitarSet gitarının üstüne
  gerçek davul / bas / vokal kanalları (MUSDB18, scripts/prepare_musdb.py) eklenir;
  etiketler değişmez, model eşliği görmezden gelmeyi öğrenir. random_augment'e
  bank verilirse eğitim zincirinin başında belli bir olasılıkla uygulanır.
- phone_condition(y, sr, rng): sabit, "telefonla odada kaydedilmiş" test koşulu.
  Gerçek telefon kayıtlarının yerini tutmaz; sadece simülasyon.
"""
import numpy as np
from scipy import signal


def colored_noise(n, color, rng):
    """white (düz), pink (1/f), brown (1/f^2) gürültü, birim RMS."""
    white = rng.standard_normal(n)
    if color == "white":
        x = white
    else:
        X = np.fft.rfft(white)
        f = np.fft.rfftfreq(n)
        f[0] = f[1]
        X /= f ** (0.5 if color == "pink" else 1.0)
        x = np.fft.irfft(X, n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def add_noise(y, snr_db, color, rng):
    rms = np.sqrt(np.mean(y ** 2)) + 1e-12
    return y + colored_noise(len(y), color, rng) * rms / (10 ** (snr_db / 20))


def reverb(y, sr, rt60, wet, rng):
    """Sentetik oda yankısı: üstel sönen gürültüden oda dürtü yanıtı."""
    n = int(sr * rt60)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)    # 60 dB sönüm rt60'ta
    ir[0] = 0.0
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-12
    wet_sig = signal.fftconvolve(y, ir)[: len(y)]
    return (1 - wet) * y + wet * wet_sig


def phone_mic(y, sr, low, high, drive):
    """Telefon mikrofonu: dar bant (low–high Hz) + hafif doyma (tanh)."""
    high = min(high, 0.45 * sr)
    sos = signal.butter(4, [low, high], btype="band", fs=sr, output="sos")
    y = signal.sosfilt(sos, y)
    if drive > 0:
        peak = np.max(np.abs(y)) + 1e-12
        y = np.tanh(drive * y / peak) / np.tanh(drive) * peak
    return y


def spectral_tilt(y, sr, low_db, high_db, f_low, f_high):
    """Hoparlör/telefon zinciri gibi: f_low altını low_db kadar kıs, f_high üstünü
    high_db kadar yükselt. Log frekansta yumuşak (sigmoid) geçişli FFT kazancı."""
    Y = np.fft.rfft(y)
    f = np.maximum(np.fft.rfftfreq(len(y), 1 / sr), 1.0)
    lf = np.log2(f)
    low = 1 / (1 + np.exp((lf - np.log2(f_low)) * 4))      # f_low altında ~1
    high = 1 / (1 + np.exp(-(lf - np.log2(f_high)) * 4))   # f_high üstünde ~1
    gain_db = -low_db * low + high_db * high
    return np.fft.irfft(Y * 10 ** (gain_db / 20), len(y))


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def tile_stem(pieces, n, rng, fade=256):
    """Rastgele seçilen parçaları rastgele yerlerinden ekleyerek n örneklik bir kanal üretir."""
    out = np.zeros(n, dtype=np.float64)
    pos = 0
    ramp = np.linspace(0, 1, fade)
    while pos < n:
        p = pieces[rng.integers(len(pieces))]
        a = rng.integers(0, max(1, len(p) // 2))
        need = n - pos
        # kalan boşluk fade'den kısaysa da en az 2*fade al, sonra kırp (yoksa sonsuz döngü)
        seg = np.asarray(p[a:a + max(need, 2 * fade)], dtype=np.float64)
        if len(seg) < 2 * fade:
            continue
        r = _rms(seg)
        if r < 1e-3:              # bu parçada bu kanal sessiz (ör. vokalsiz bölüm)
            continue
        seg = seg / r
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]
        seg = seg[:need]
        out[pos:pos + len(seg)] = seg
        pos += len(seg)
    return out


def add_accompaniment(y, bank, rng, snr_db, parts=None):
    """y'ye davul/bas/vokal ekler; gitar / eşlik RMS oranı snr_db olur.

    bank: {"drums": [dizi...], "bass": [...], "vocals": [...]} (aynı örnekleme hızında).
    parts verilmezse her kanal belli bir olasılıkla seçilir (en az biri).
    """
    if parts is None:
        probs = {"drums": 0.85, "bass": 0.7, "vocals": 0.5}
        parts = [k for k, q in probs.items() if rng.random() < q] or ["drums"]
    acc = np.zeros(len(y))
    for k in parts:
        gain = 10 ** (rng.uniform(-6, 0) / 20) if len(parts) > 1 else 1.0
        acc += gain * tile_stem(bank[k], len(y), rng)
    scale = _rms(y) / (_rms(acc) + 1e-12) / (10 ** (snr_db / 20))
    return y + scale * acc


def random_augment(y, sr, rng, eq=False, bank=None, mix_p=0.7):
    if bank is not None and rng.random() < mix_p:
        y = add_accompaniment(y, bank, rng, snr_db=rng.uniform(-3, 12))
    if rng.random() < 0.5:
        y = reverb(y, sr, rt60=rng.uniform(0.2, 1.0), wet=rng.uniform(0.2, 0.6), rng=rng)
    if rng.random() < 0.5:
        y = phone_mic(y, sr, low=rng.uniform(100, 400), high=rng.uniform(3000, 9000),
                      drive=rng.choice([0.0, rng.uniform(1.0, 4.0)]))
    if rng.random() < 0.7:
        y = add_noise(y, snr_db=rng.uniform(10, 35),
                      color=rng.choice(["white", "pink", "brown"]), rng=rng)
    if eq and rng.random() < 0.5:
        y = spectral_tilt(y, sr, low_db=rng.uniform(0, 24), high_db=rng.uniform(-6, 18),
                          f_low=rng.uniform(100, 300), f_high=rng.uniform(1500, 4000))
    y = y / (np.max(np.abs(y)) + 1e-12)          # load_audio gibi tepe = 1
    return y * rng.uniform(0.1, 1.0)            # ses seviyesi


def phone_condition(y, sr, rng):
    """Sabit test koşulu: orta yankılı oda + telefon bandı (200–5000 Hz) + pembe gürültü (15 dB) + kısık ses."""
    y = reverb(y, sr, rt60=0.6, wet=0.4, rng=rng)
    y = phone_mic(y, sr, low=200, high=5000, drive=2.0)
    y = add_noise(y, snr_db=15, color="pink", rng=rng)
    y = y / (np.max(np.abs(y)) + 1e-12)
    return 0.3 * y
