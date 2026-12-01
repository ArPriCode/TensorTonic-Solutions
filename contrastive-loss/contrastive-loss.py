import numpy as np


def contrastive_loss(
    a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean"
) -> float:
  a_arr = np.atleast_2d(np.asarray(a, dtype=float))
  b_arr = np.atleast_2d(np.asarray(b, dtype=float))
  y_arr = np.asarray(y, dtype=float)

  d = np.linalg.norm(a_arr - b_arr, axis=1)
  pos_loss = y_arr * (d**2)
  neg_loss = (1.0 - y_arr) * (np.maximum(0.0, margin - d) ** 2)
  losses = pos_loss + neg_loss

  if reduction == "mean":
    return float(np.mean(losses))
  if reduction == "sum":
    return float(np.sum(losses))
  raise ValueError(f"Unsupported reduction: {reduction}")