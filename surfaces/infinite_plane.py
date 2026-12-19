import numpy as np


class InfinitePlane:
    def __init__(self, normal, offset, material_index):
        n = np.array(normal, dtype=float)
        norm = np.linalg.norm(n)
        self.normal = n / norm
        self.offset = float(offset) / norm   # keep P . N = c consistent after normalizing N
        self.material_index = int(material_index)

    def intersect(self, origins, directions):
        denom = directions @ self.normal
        numer = self.offset - origins @ self.normal
        parallel = np.abs(denom) < 1e-12
        t = numer / np.where(parallel, 1.0, denom)
        return np.where(parallel | (t <= 0), np.inf, t)

    def normal_at(self, points, directions):
        return np.broadcast_to(self.normal, points.shape).copy()
