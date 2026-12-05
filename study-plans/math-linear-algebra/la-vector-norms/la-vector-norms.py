import numpy as np

def vector_norms(v: list) -> np.ndarray:
    """
    Returns a float64 array containing the L1, L2, and infinity norms.
    """
    v1 = sum([abs(x) for x in v])
    v2 = np.sqrt(sum([x**2 for x in v]))
    v_inf = max([abs(x) for x in v])

    return [v1, v2, v_inf]