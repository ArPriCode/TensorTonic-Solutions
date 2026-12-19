def decision_tree_split(X: list, y: list) -> list:
    n_samples = len(y)
    n_features = len(X[0])

    def gini(labels):
        total = len(labels)
        if total == 0:
            return 0.0
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        return 1.0 - sum((c / total) ** 2 for c in counts.values())

    parent_gini = gini(y)
    best_gain = -1.0
    best_feature = 0
    best_threshold = 0.0

    for feature_idx in range(n_features):
        unique_vals = sorted(set(row[feature_idx] for row in X))
        for i in range(len(unique_vals) - 1):
            threshold = (unique_vals[i] + unique_vals[i + 1]) / 2.0
            left_y = []
            right_y = []
            for row, label in zip(X, y):
                if row[feature_idx] <= threshold:
                    left_y.append(label)
                else:
                    right_y.append(label)
            if not left_y or not right_y:
                continue
            weighted_gini = (len(left_y) / n_samples) * gini(left_y) + (len(right_y) / n_samples) * gini(right_y)
            gain = parent_gini - weighted_gini
            if gain > best_gain:
                best_gain = gain
                best_feature = feature_idx
                best_threshold = threshold

    return [best_feature, best_threshold]