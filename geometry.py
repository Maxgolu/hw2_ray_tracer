import numpy as np

EPSILON = 1e-6


def nearest_hit(origins, directions, surfaces):
    """Closest intersection of each ray with any surface.

    origins, directions: (N, 3) arrays, directions unit length.
    Returns:
        t        (N,)    distance to the hit, np.inf when the ray hits nothing
        idx      (N,)    index into `surfaces` of the hit surface, -1 when none
        points   (N, 3)  hit points (undefined where idx == -1)
        normals  (N, 3)  unit normals at the hit points (undefined where idx == -1)
    """
    n = origins.shape[0]
    if len(surfaces) == 0:
        return (np.full(n, np.inf), np.full(n, -1),
                np.zeros((n, 3)), np.zeros((n, 3)))

    all_t = np.stack([s.intersect(origins, directions) for s in surfaces])  # (S, N)
    all_t = np.where(all_t > EPSILON, all_t, np.inf)
    idx = np.argmin(all_t, axis=0)
    t = all_t[idx, np.arange(n)]
    idx = np.where(np.isfinite(t), idx, -1)

    points = origins + t[:, None] * directions
    normals = np.zeros((n, 3))
    for i, s in enumerate(surfaces):
        mask = idx == i
        if np.any(mask):
            normals[mask] = s.normal_at(points[mask], directions[mask])
    return t, idx, points, normals
