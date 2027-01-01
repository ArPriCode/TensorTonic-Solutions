import numpy as np

def information_gain(y: list, split_mask: list) -> float:
    y = np.asarray(y)
    mask = np.asarray(split_mask, dtype=bool)
    
    n = len(y)
    if n == 0:
        return 0.0
        
    y_left = y[mask]
    y_right = y[~mask]
    
    n_left = len(y_left)
    n_right = len(y_right)
    
    if n_left == 0 or n_right == 0:
        return 0.0
        
    def entropy(labels):
        _, counts = np.unique(labels, return_counts=True)
        probs = counts / counts.sum()
        return -np.sum(probs * np.log2(probs))
        
    ig = entropy(y) - (n_left / n) * entropy(y_left) - (n_right / n) * entropy(y_right)
    return float(ig)