import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    def _node_gini(y: list) -> float:
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1.0 - float(np.sum(probs ** 2))

    n_left = len(y_left)
    n_right = len(y_right)
    total = n_left + n_right

    if total == 0:
        return 0.0

    weighted_gini = (n_left / total) * _node_gini(y_left) + (n_right / total) * _node_gini(y_right)
    return float(weighted_gini)