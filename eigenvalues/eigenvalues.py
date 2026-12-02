import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    eigenvalues = np.linalg.eigvals(np.asarray(matrix, dtype=float))
    return np.sort(eigenvalues.real).astype(float)