import numpy as np


class Cube:
    def __init__(self, position, scale, material_index):
        self.position = np.array(position, dtype=float)
        self.scale = float(scale)
        self.material_index = int(material_index)
        half = self.scale / 2.0
        self.min_corner = self.position - half
        self.max_corner = self.position + half

    def intersect(self, origins, directions):
        """Slab method, vectorized over rays."""
        safe_dirs = np.where(np.abs(directions) < 1e-12, 1e-12, directions)
        t1 = (self.min_corner - origins) / safe_dirs
        t2 = (self.max_corner - origins) / safe_dirs
        t_in_axis = np.minimum(t1, t2)     # (N, 3)
        t_out_axis = np.maximum(t1, t2)
        t_in = np.max(t_in_axis, axis=1)
        t_out = np.min(t_out_axis, axis=1)
        hit = (t_in <= t_out) & (t_out > 0)
        t = np.where(t_in > 0, t_in, t_out)  # origin inside the box -> exit face
        return np.where(hit, t, np.inf)

    def normal_at(self, points, directions):
        """Face whose plane the point lies on: the axis with the largest |offset| from center,
        relative to the half edge."""
        rel = (points - self.position) / (self.scale / 2.0)
        axis = np.argmax(np.abs(rel), axis=1)
        normals = np.zeros_like(points)
        rows = np.arange(points.shape[0])
        normals[rows, axis] = np.sign(rel[rows, axis])
        return normals
