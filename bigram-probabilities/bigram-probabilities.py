import numpy as np

def bigram_probabilities(tokens: list) -> dict:
    vocab = sorted(set(tokens))
    vocab_size = len(vocab)
    token_to_idx = {token: i for i, token in enumerate(vocab)}
    
    counts = np.zeros((vocab_size, vocab_size), dtype=int)
    for w1, w2 in zip(tokens[:-1], tokens[1:]):
        counts[token_to_idx[w1], token_to_idx[w2]] += 1
        
    row_sums = counts.sum(axis=1, keepdims=True)
    probabilities = (counts + 1) / (row_sums + vocab_size)
    
    return {
        "vocab": vocab,
        "counts": counts,
        "probabilities": probabilities
    }