"""Ses augmentation'ı (proposal: gürültü, oda yankısı, ses seviyesi, telefon mikrofonu).

Her şey ses dalgası üzerinde, CQT'den önce uygulanır. Uzunluk değişmez, böylece
frame'ler ve etiketler aynı kalır.

- random_augment(y, sr, rng): eğitim için rastgele zincir. Her adım belli bir
  olasılıkla ve rastgele şiddetle uygulanır.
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


def random_augment(y, sr, rng):
    if rng.random() < 0.5:
        y = reverb(y, sr, rt60=rng.uniform(0.2, 1.0), wet=rng.uniform(0.2, 0.6), rng=rng)
    if rng.random() < 0.5:
        y = phone_mic(y, sr, low=rng.uniform(100, 400), high=rng.uniform(3000, 9000),
                      drive=rng.choice([0.0, rng.uniform(1.0, 4.0)]))
    if rng.random() < 0.7:
        y = add_noise(y, snr_db=rng.uniform(10, 35),
                      color=rng.choice(["white", "pink", "brown"]), rng=rng)
    y = y / (np.max(np.abs(y)) + 1e-12)          # load_audio gibi tepe = 1
    return y * rng.uniform(0.1, 1.0)            # ses seviyesi


def phone_condition(y, sr, rng):
    """Sabit test koşulu: orta yankılı oda + telefon bandı (200–5000 Hz) + pembe gürültü (15 dB) + kısık ses."""
    y = reverb(y, sr, rt60=0.6, wet=0.4, rng=rng)
    y = phone_mic(y, sr, low=200, high=5000, drive=2.0)
    y = add_noise(y, snr_db=15, color="pink", rng=rng)
    y = y / (np.max(np.abs(y)) + 1e-12)
    return 0.3 * y
