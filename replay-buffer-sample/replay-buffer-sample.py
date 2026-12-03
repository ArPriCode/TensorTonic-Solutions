import numpy as np

def replay_buffer_sample(buffer: list, batch_size: int, seed: int) -> list:
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(buffer), size=batch_size, replace=False)
    indices.sort()
    return [buffer[i] for i in indices]