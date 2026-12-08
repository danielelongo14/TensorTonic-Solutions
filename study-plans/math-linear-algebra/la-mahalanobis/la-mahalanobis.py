import numpy as np

def mahalanobis_distance(x: list, mean: list, cov: list) -> float:
    """
    Returns the Mahalanobis distance as a Python float.
    """
    diff = np.asarray(x, float) - np.asarray(mean, float)

    y = np.linalg.solve(cov, diff)

    return np.sqrt(y @ diff)