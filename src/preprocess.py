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

# Recordings come from 50 Hz AND 60 Hz environments (7 of 28 train sessions, test files 3 and 5 are 60 Hz).
# Mains lines + 2nd harmonics inside our 20-125 Hz band: 50, 60, 100 (=2x50, also 3x50 aliased), 120 (=2x60).
MAINS_ALL = (50.0, 60.0, 100.0, 120.0)
_SOS_MAINS = {f: tf2sos(*iirnotch(f, Q=30, fs=FS)) for f in MAINS_ALL}


def filter_emg(x: np.ndarray, notch: bool = True) -> np.ndarray:
    """Zero-phase band-pass (+ 50 Hz notch) along axis 0. x: (n_samples, n_ch)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    padlen = min(3 * (2 * len(_SOS_BP) + 1), len(x) - 1)
    y = sosfiltfilt(_SOS_BP, x, axis=0, padlen=padlen)
    if notch:
        y = sosfiltfilt(_SOS_NOTCH, y, axis=0, padlen=min(9, len(x) - 1))
    return y


def notch_mains(x: np.ndarray, freqs=MAINS_ALL, n_emg: int = 8, padlen: int = 9, reps: int = 2) -> np.ndarray:
    """Remove 50 AND 60 Hz mains (+ 2nd harmonics) from the EMG columns of one window.

    Each notch (Q=30, ~2-4 Hz wide) is applied `reps` times: one pass leaves the strongest
    test mains (file 5, 60 Hz at +33 dB) 10 dB above the EMG floor; two passes put every
    mains line in every file below the floor while keeping ~77% of the EMG power (exp009).

    A pre-filter on the raw (n_rows, 14) window: everything downstream (features, covariances,
    CNN input) then sees mains-free EMG, whichever country/building the recording was made in.
    IMU columns are returned unchanged.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    e = x[:, :n_emg] - x[:, :n_emg].mean(0)
    for f in freqs:
        for _ in range(reps):
            e = sosfiltfilt(_SOS_MAINS[f], e, axis=0, padlen=min(padlen, len(e) - 1))
    x[:, :n_emg] = e
    return x.astype(np.float32)


def notch_mains_all(X: list, n_jobs: int = -1, **kw) -> list:
    """notch_mains() over a list of windows, in parallel."""
    from joblib import Parallel, delayed
    chunks = np.array_split(np.arange(len(X)), 72)
    parts = Parallel(n_jobs=n_jobs)(delayed(lambda xs: [notch_mains(x, **kw) for x in xs])([X[i] for i in c])
                                    for c in chunks if len(c))
    return [x for p in parts for x in p]


def mains_hz(X: list, n_emg: int = 8) -> int:
    """50 or 60: which mains line is stronger in these raw (un-notched) windows of ONE recording.

    Label-free and available for every file (train session, test file, live buffer). Used to tell the two
    hardware sites of this dataset apart (exp008 / exp027): power within +-1 Hz of 50 Hz vs of 60 Hz, summed
    over channels and windows."""
    p50 = p60 = 0.0
    for x in X:
        e = np.asarray(x, np.float64)[:, :n_emg]
        e = (e - e.mean(0)) * np.hanning(len(e))[:, None]
        spec = np.abs(np.fft.rfft(e, axis=0)) ** 2
        f = np.fft.rfftfreq(len(e), 1 / FS)
        p50 += spec[np.abs(f - 50.0) <= 1.0].sum()
        p60 += spec[np.abs(f - 60.0) <= 1.0].sum()
    return 60 if p60 > p50 else 50


def rms(x: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.sqrt(np.mean(np.square(x), axis=axis))


def moving_rms(x: np.ndarray, win: int) -> np.ndarray:
    """Centered moving RMS along axis 0 (envelope)."""
    k = np.ones(win) / win
    sq = np.square(x)
    if sq.ndim == 1:
        return np.sqrt(np.convolve(sq, k, mode="same"))
    return np.sqrt(np.stack([np.convolve(sq[:, c], k, mode="same") for c in range(sq.shape[1])], 1))
