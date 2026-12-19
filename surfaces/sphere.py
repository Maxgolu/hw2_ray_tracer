import numpy as np


class Sphere:
    def __init__(self, position, radius, material_index):
        self.position = np.array(position, dtype=float)
        self.radius = float(radius)
        self.material_index = int(material_index)

    def intersect(self, origins, directions):
        """origins, directions: (N, 3). Returns t of shape (N,), np.inf where there is no hit.
        Directions are assumed to be unit length."""
        m = origins - self.position
        b = 2.0 * np.sum(m * directions, axis=1)
        c = np.sum(m * m, axis=1) - self.radius ** 2
        disc = b * b - 4.0 * c
        hit = disc >= 0
        sqrt_disc = np.sqrt(np.where(hit, disc, 0.0))
        t_near = (-b - sqrt_disc) / 2.0
        t_far = (-b + sqrt_disc) / 2.0
        # Nearest positive root (origin may be inside the sphere)
        t = np.where(t_near > 0, t_near, t_far)
        return np.where(hit & (t > 0), t, np.inf)

    def normal_at(self, points, directions):
        return (points - self.position) / self.radius
