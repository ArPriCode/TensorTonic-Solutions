import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    arr = np.asarray(x, dtype=float)
    mean = np.mean(arr)
    var = float(np.sum((arr - mean) ** 2) / (len(arr) - 1))
    std = float(np.sqrt(var))
    return {"variance": var, "standard_deviation": std}