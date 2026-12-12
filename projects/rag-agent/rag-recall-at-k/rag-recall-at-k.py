def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    top_k_set = set(retrieved_ids[:k])
    expected_set = set(expected_ids)
    return len(top_k_set.intersection(expected_set)) / len(expected_set)