import numpy as np

def confusion_matrix_norm(y_true: list, y_pred: list, num_classes: int | None = None, normalize: str = "none") -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if num_classes is None:
        if y_true.size == 0 and y_pred.size == 0:
            K = 0
        else:
            K = int(max(y_true.max(initial=0), y_pred.max(initial=0))) + 1
    else:
        K = num_classes

    if K == 0:
        cm = np.zeros((0, 0), dtype=int)
    else:
        indices = y_true * K + y_pred
        cm = np.bincount(indices, minlength=K * K).reshape(K, K)

    if normalize == "none":
        return cm

    cm_float = cm.astype(float)

    if normalize == "true":
        row_sums = cm_float.sum(axis=1, keepdims=True)
        return np.divide(cm_float, row_sums, out=np.zeros_like(cm_float), where=row_sums != 0)
    elif normalize == "pred":
        col_sums = cm_float.sum(axis=0, keepdims=True)
        return np.divide(cm_float, col_sums, out=np.zeros_like(cm_float), where=col_sums != 0)
    elif normalize == "all":
        total = cm_float.sum()
        return np.divide(cm_float, total, out=np.zeros_like(cm_float), where=total != 0)
    else:
        raise ValueError(f"Unsupported normalize mode: {normalize}")