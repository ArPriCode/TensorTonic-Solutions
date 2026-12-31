import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    
    abs_error = np.abs(y_true_arr - y_pred_arr)
    
    loss = np.where(
        abs_error <= delta,
        0.5 * abs_error ** 2,
        delta * abs_error - 0.5 * delta ** 2
    )
    
    return float(np.mean(loss))