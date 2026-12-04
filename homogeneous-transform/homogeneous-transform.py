import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)
    
    is_single = (pts.ndim == 1)
    if is_single:
        pts = pts.reshape(1, 3)
        
    # Append a column of 1s to convert to homogeneous coordinates (N, 4)
    ones = np.ones((pts.shape[0], 1), dtype=pts.dtype)
    pts_h = np.hstack([pts, ones])
    
    # Apply transformation: (T @ pts_h.T).T is equivalent to pts_h @ T.T
    transformed_h = pts_h @ T.T
    
    # Extract the first three coordinates (x', y', z')
    result = transformed_h[:, :3]
    
    return result.reshape(3,) if is_single else result