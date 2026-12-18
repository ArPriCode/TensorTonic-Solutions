import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    X_arr = np.array(X, dtype=float)
    y_arr = np.array(y, dtype=float)
    d = X_arr.shape[1]
    I = np.eye(d)
    w = np.linalg.inv(X_arr.T @ X_arr + lam * I) @ (X_arr.T @ y_arr)
    return w.tolist()