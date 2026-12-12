import math
from collections import defaultdict


def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    eps = 1e-9
    n = len(X_train)
    num_features = len(X_train[0])

    grouped = defaultdict(list)
    for x, y in zip(X_train, y_train):
        grouped[y].append(x)

    model = {}
    for c, rows in grouped.items():
        n_c = len(rows)
        log_prior = math.log(n_c / n)
        means = []
        variances = []
        for j in range(num_features):
            col = [row[j] for row in rows]
            mean = sum(col) / n_c
            var = sum((val - mean) ** 2 for val in col) / n_c + eps
            means.append(mean)
            variances.append(var)
        model[c] = (log_prior, means, variances)

    predictions = []
    for x in X_test:
        best_class = None
        best_log_post = -float("inf")
        for c, (log_prior, means, variances) in model.items():
            log_post = log_prior
            for j in range(num_features):
                var = variances[j]
                diff = x[j] - means[j]
                log_post += -0.5 * math.log(2 * math.pi * var) - (diff ** 2) / (2 * var)
            if log_post > best_log_post:
                best_log_post = log_post
                best_class = c
        predictions.append(int(best_class))

    return predictions