"""Small checks for shading.py. Run:  python check_shading.py

Every expected number can be worked out by hand; the comment above each check shows how.
"""
import numpy as np

from light import Light
from material import Material
from scene_settings import SceneSettings
from shading import Scene, light_factor, local_color
from surfaces.cube import Cube
from surfaces.infinite_plane import InfinitePlane
from surfaces.sphere import Sphere


def make_scene(surfaces, light, grid=1, specular=(0, 0, 0), shininess=1):
    material = Material([0.8, 0.4, 0.2], list(specular), [0, 0, 0], shininess, 0)
    return Scene(SceneSettings([0, 0, 0], float(grid), 5.0), [material], surfaces, [light])


def color_at_origin(scene, direction):
    """Colour of the floor point (0, 0, 0), normal (0, 1, 0), for a ray arriving along `direction`."""
    d = np.array([direction], dtype=float)
    d /= np.linalg.norm(d)
    return local_color(np.zeros((1, 3)), np.array([[0.0, 1.0, 0.0]]), d, np.array([0]), scene)[0]


def report(name, got, expected, tol=1e-6):
    ok = np.allclose(got, expected, atol=tol)
    print("{}  {}\n      got {}, expected {}".format(
        "PASS" if ok else "FAIL", name, np.round(got, 3), np.round(expected, 3)))


floor = InfinitePlane([0, 1, 0], 0, 1)
down = (0, -1, 0)

# STEP 1. Light at (3, 4, 0): L = (0.6, 0.8, 0), so N.L = 0.8. Light colour 0.5.
# diffuse = 0.8 * (0.8, 0.4, 0.2) * 0.5
side_light = Light([3, 4, 0], [0.5, 0.5, 0.5], 1, 1, 0)
report("1  diffuse", color_at_origin(make_scene([floor], side_light), down), [0.32, 0.16, 0.08])

# STEP 1. A light below the floor adds nothing (this is what max(..., 0) is for).
below = Light([3, -4, 0], [1, 1, 1], 1, 0, 0)
report("1  light behind the surface",
       color_at_origin(make_scene([floor], below, specular=(1, 1, 1)), down), [0, 0, 0])

# STEP 2. Seen from straight above, V = (0, 1, 0) and R = (-0.6, 0.8, 0), so R.V = 0.8.
# specular = 0.8^2 * 1 * 0.5 (light colour) * 0.5 (specular intensity) = 0.16, plus the diffuse above.
half_spec = Light([3, 4, 0], [0.5, 0.5, 0.5], 0.5, 1, 0)
report("2  specular", color_at_origin(make_scene([floor], half_spec, specular=(1, 1, 1), shininess=2), down),
       [0.48, 0.32, 0.24])

# STEP 3. A ball between the point and the light: factor = 1 - shadow_intensity.
top_light = Light([0, 10, 0], [1, 1, 1], 1, 0.9, 0)
ball = Sphere([0, 5, 0], 1, 1)
points = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
report("3  hard shadow (blocked, free)",
       light_factor(points, top_light, make_scene([floor, ball], top_light)), [0.1, 1.0])

# STEP 3. A ball beyond the light does not block it (compare t with the distance to the light).
far_ball = Sphere([0, 20, 0], 1, 1)
report("3  object behind the light",
       light_factor(points[:1], top_light, make_scene([floor, far_ball], top_light)), [1.0])

# STEP 4. A big box whose edge is exactly under the light centre hides half of the light square,
# so the fraction is 0.5 and the factor is (1 - 0.8) + 0.8 * 0.5 = 0.6.
wide_light = Light([0, 10, 0], [1, 1, 1], 1, 0.8, 2)
box = Cube([2, 5, 0], 4, 1)
many = np.zeros((2000, 3))
soft = light_factor(many, wide_light, make_scene([floor, box], wide_light, grid=4))
report("4  soft shadow, average", soft.mean(), 0.6, tol=0.02)
