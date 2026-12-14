import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    if negative_keep_rate == 1.0 or arr.size == 0:
        return arr.copy()
    return arr / (arr + (1.0 - arr) / negative_keep_rate)