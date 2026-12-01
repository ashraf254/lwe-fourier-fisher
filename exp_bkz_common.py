import numpy as np
from lwe import center
n, q, beta, se, M = 80, 3329, 20, 3.0, 8000
def sample(data, s, rng):
    A, b, E = [], [], []
    for A_sub, R, Ar in data["blocks"]:
        e = np.rint(rng.normal(0, se, len(A_sub))).astype(np.int64)
        A.append(Ar); b.append(center(R @ np.mod(A_sub @ s + e, q), q)); E.append(R @ e)
    return np.vstack(A)[:M], np.concatenate(b)[:M], np.concatenate(E)[:M]

