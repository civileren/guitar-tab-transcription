"""Audio -> CQT, TabCNN (Wiggins & Kim, 2019) ile aynı ayarlar.

TabCNN (andywiggins/tab-cnn, data/TabDataReprGen.py):
  - kaynak: audio_mic (mikrofon kaydı, 44.1 kHz)
  - librosa.util.normalize ile tepe değeri 1'e çekilir
  - 22050 Hz'e downsample
  - |CQT|: hop 512, 192 bin, oktav başına 24 bin (log yok)
"""
import librosa
import numpy as np
import soundfile as sf


def load_audio(path, sr):
    y, sr_orig = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = librosa.util.normalize(y)
    if sr_orig != sr:
        y = librosa.resample(y, orig_sr=sr_orig, target_sr=sr)
    return y


def compute_cqt(y, sr, hop_length, n_bins, bins_per_octave):
    """(frame sayısı, n_bins) şeklinde float32 CQT genliği döndürür."""
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop_length,
                           n_bins=n_bins, bins_per_octave=bins_per_octave))
    return C.T.astype(np.float32)
