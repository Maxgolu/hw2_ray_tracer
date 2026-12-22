"""Colour of a ray: local (Phong + shadows) shading, then reflection / transparency.

Everything is vectorised over rays, as in the rest of the project: arrays are (N, 3) or (N,).

    trace_rays      what main() calls. Finds the hits and fills in the colours.
    local_color     Phong: diffuse + specular, summed over the lights
    light_factor    how much of one light reaches each point, in [0, 1]
    reaches         is the way from a point to a spot on the light free?
"""
import numpy as np

from geometry import EPSILON, nearest_hit


class Scene:
    """The parsed scene, with material attributes as arrays so they can be indexed per hit."""

    def __init__(self, scene_settings, materials, surfaces, lights):
        self.surfaces = surfaces
        self.lights = lights
        self.background = np.array(scene_settings.background_color, dtype=float)
        self.shadow_grid = int(scene_settings.root_number_shadow_rays)
        self.max_recursions = int(scene_settings.max_recursions)

        # Row k of each array belongs to materials[k]
        self.diffuse = np.array([m.diffuse_color for m in materials], dtype=float)
        self.specular = np.array([m.specular_color for m in materials], dtype=float)
        self.reflection = np.array([m.reflection_color for m in materials], dtype=float)
        self.shininess = np.array([m.shininess for m in materials], dtype=float)
        self.transparency = np.array([m.transparency for m in materials], dtype=float)

        # surface index -> row in the material arrays (material_index is 1-based)
        self.surface_material = np.array([s.material_index - 1 for s in surfaces], dtype=int)


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def dot(a, b):
    """Row-wise dot product: (N, 3), (N, 3) -> (N,)"""
    return np.sum(a * b, axis=-1)


def trace_rays(origins, directions, scene, depth=0):
    """Colour of every ray. origins, directions: (N, 3), directions unit length. Returns (N, 3)."""
    colors = np.tile(scene.background, (origins.shape[0], 1))
    t, idx, points, normals = nearest_hit(origins, directions, scene.surfaces)
    hit = idx >= 0
    if not np.any(hit):
        return colors

    # From here on, only the M rays that hit something
    points, normals, directions = points[hit], normals[hit], directions[hit]
    mat = scene.surface_material[idx[hit]]      # (M,) row in the material arrays

    # A plane can be seen from behind and a sphere from inside: make N face the viewer
    normals = np.where(dot(normals, directions)[:, None] > 0, -normals, normals)

    color = local_color(points, normals, directions, mat, scene)

    # STEP 5, 6 (last part of the assignment): reflection and transparency go here.
    # They call trace_rays(..., depth + 1) and combine the result with `color` (spec 6.2).

    colors[hit] = color
    return colors


def local_color(points, normals, directions, mat, scene):
    """Diffuse + specular of every hit point, summed over the lights. Returns (M, 3).

    points, normals, directions: (M, 3). directions is the ray that arrived at the point,
    so the direction towards the viewer is V = -directions.
    mat: (M,) material row, so scene.diffuse[mat] is the (M, 3) diffuse colour per point.
    """
    color = np.zeros_like(points)
    view = -directions                                      # V: from the point to the viewer

    for light in scene.lights:
        light_color = np.array(light.color)
        to_light = normalize(np.array(light.position) - points)     # L
        n_dot_l = dot(normals, to_light)
        facing = n_dot_l > 0                                # False: the light is behind the surface

        # Diffuse: strongest when the surface faces the light directly
        diffuse = np.maximum(n_dot_l, 0)[:, None] * scene.diffuse[mat]

        # Specular: strongest when the mirrored light direction R points at the viewer
        reflected = 2 * n_dot_l[:, None] * normals - to_light       # R
        r_dot_v = np.maximum(dot(reflected, view), 0)
        highlight = np.where(facing, r_dot_v ** scene.shininess[mat], 0)
        specular = highlight[:, None] * scene.specular[mat] * light.specular_intensity

        received = light_factor(points, light, scene)[:, None]
        color += (diffuse + specular) * light_color * received
    return color


def light_factor(points, light, scene):
    """Fraction of the light that reaches every point: 1 = fully lit. Returns (M,)."""
    light_position = np.array(light.position)
    m, n = points.shape[0], scene.shadow_grid

    if n == 1:
        # A single ray means a hard shadow (spec section 7), so aim at the light itself
        fraction = reaches(points, light_position, scene.surfaces)
    else:
        # u, v: two directions that span the plane perpendicular to the light-point ray
        w = normalize(points - light_position)
        helper = np.where(np.abs(w[:, :1]) > 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
        u = normalize(np.cross(w, helper))
        v = np.cross(w, u)

        # Square of side light.radius around the light, n x n cells, one random spot per cell
        cell = light.radius / n
        arrived = np.zeros(m)
        for i in range(n):
            for j in range(n):
                x = (i + np.random.rand(m)) * cell - light.radius / 2
                y = (j + np.random.rand(m)) * cell - light.radius / 2
                spot = light_position + x[:, None] * u + y[:, None] * v
                arrived += reaches(points, spot, scene.surfaces)
        fraction = arrived / (n * n)

    return (1 - light.shadow_intensity) + light.shadow_intensity * fraction


def reaches(points, targets, surfaces):
    """True where nothing stands between a point and its target. Returns (M,) booleans."""
    offset = targets - points
    distance = np.linalg.norm(offset, axis=1)
    directions = offset / distance[:, None]

    clear = np.ones(points.shape[0], dtype=bool)
    for surface in surfaces:
        # The nearest hit is not needed here: one surface in the way is enough
        t = surface.intersect(points, directions)
        clear &= (t <= EPSILON) | (t >= distance - EPSILON)
    return clear
