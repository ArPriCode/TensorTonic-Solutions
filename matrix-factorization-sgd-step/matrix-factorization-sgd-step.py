import numpy as np

def matrix_factorization_sgd_step(U: list, V: list, r: float, lr: float, reg: float) -> list:
    u = np.asarray(U, dtype=float)
    v = np.asarray(V, dtype=float)
    
    e = r - np.dot(u, v)
    
    u_new = u + lr * (e * v - reg * u)
    v_new = v + lr * (e * u - reg * v)
    
    return [u_new.tolist(), v_new.tolist()]