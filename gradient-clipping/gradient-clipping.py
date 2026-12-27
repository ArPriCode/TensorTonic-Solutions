import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    arr = np.asarray(g, dtype=float)
    norm = np.linalg.norm(arr)
    if norm > max_norm:
        return arr * (max_norm / norm)
    return arr