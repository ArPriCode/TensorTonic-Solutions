import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    W_arr = np.asarray(W, dtype=float)
    b_arr = np.asarray(b, dtype=float)

    N, C_in, H, W_in = x_arr.shape
    C_out, _, K_H, K_W = W_arr.shape

    H_out = H - K_H + 1
    W_out = W_in - K_W + 1

    out = np.zeros((N, C_out, H_out, W_out), dtype=float)

    for n in range(N):
        for c in range(C_out):
            for i in range(H_out):
                for j in range(W_out):
                    patch = x_arr[n, :, i:i + K_H, j:j + K_W]
                    out[n, c, i, j] = np.sum(patch * W_arr[c]) + b_arr[c]

    return out