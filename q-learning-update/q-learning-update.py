import numpy as np

def q_learning_update(Q: list, s: int, a: int, r: float, s_next: int, alpha: float, gamma: float) -> np.ndarray:
    updated_q = np.array(Q, dtype=float, copy=True)
    target = r + gamma * np.max(updated_q[s_next])
    updated_q[s, a] = updated_q[s, a] + alpha * (target - updated_q[s, a])
    return updated_q