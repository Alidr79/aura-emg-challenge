"""Signal preprocessing shared by notebooks and models.

The Aura band samples EMG at 250 Hz (verified: mains hum lands at exactly
50 Hz when each row is treated as one 1/250 s sample). Timestamps `t` are
packet arrival times and must NOT be used as a sample clock.
"""
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

FS = 250.0
BAND = (20.0, 115.0)   # sEMG band usable below Nyquist (125 Hz)
MAINS = 50.0

_SOS_BP = butter(4, BAND, btype="bandpass", fs=FS, output="sos")
_SOS_NOTCH = tf2sos(*iirnotch(MAINS, Q=30, fs=FS))
_SOS_HP_IMU = butter(2, 0.5, btype="highpass", fs=FS, output="sos")


def filter_emg(x: np.ndarray, notch: bool = True) -> np.ndarray:
    """Zero-phase band-pass (+ 50 Hz notch) along axis 0. x: (n_samples, n_ch)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    padlen = min(3 * (2 * len(_SOS_BP) + 1), len(x) - 1)
    y = sosfiltfilt(_SOS_BP, x, axis=0, padlen=padlen)
    if notch:
        y = sosfiltfilt(_SOS_NOTCH, y, axis=0, padlen=min(9, len(x) - 1))
    return y


def rms(x: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.sqrt(np.mean(np.square(x), axis=axis))


def moving_rms(x: np.ndarray, win: int) -> np.ndarray:
    """Centered moving RMS along axis 0 (envelope)."""
    k = np.ones(win) / win
    sq = np.square(x)
    if sq.ndim == 1:
        return np.sqrt(np.convolve(sq, k, mode="same"))
    return np.sqrt(np.stack([np.convolve(sq[:, c], k, mode="same") for c in range(sq.shape[1])], 1))
