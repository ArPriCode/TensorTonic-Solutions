import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    if shuffle:
        indices = np.random.default_rng(seed).permutation(N)
    else:
        indices = np.arange(N)

    folds = np.array_split(indices, k)
    result = []

    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate(folds[:i] + folds[i + 1:])
        result.append({"train_idx": train_idx, "val_idx": val_idx})

    return result