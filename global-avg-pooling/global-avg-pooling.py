import numpy as np

def global_avg_pool(x: list) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.mean(arr, axis=(-2, -1))