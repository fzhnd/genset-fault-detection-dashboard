"""Memuat data dan mengubah sinyal getaran ke domain frekuensi."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FS = 800          # sampling rate (Hz)
N_SAMPLES = 4000  # 5 detik per rekaman
FREQ = np.fft.rfftfreq(N_SAMPLES, 1 / FS)


def load_data(path=Path(__file__).parent / "data.zip"):
    with zipfile.ZipFile(path) as z:
        def read(name, **kw):
            member = next(m for m in z.namelist() if m.endswith(name))
            with z.open(member) as f:
                return pd.read_csv(f, header=None, **kw).values
        X = read("genset_vibration.csv", dtype="float32")
        y = read("genset_label.csv").ravel()
    return X, y


def spectrum(signals):
    return np.abs(np.fft.rfft(signals, axis=-1)).astype("float32")
