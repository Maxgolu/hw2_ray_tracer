# HW2 – Ray Tracer (Python)

Course: Foundations of Computer Vision & Image Processing, Fall 2026.
Assignment spec: `Assignment_2___Ray_Tracing.pdf` (one folder up).

A ray tracer that reads a text scene file and renders a PNG.
Only `numpy` and `PIL` are allowed.

## Run

```bash
python ray_tracer.py scenes/pool.txt output/pool.png --width 500 --height 500
```

`scenes/pool_reference.png` is what `pool.txt` should look like when everything is done.
Soft shadows are random, so the match is visual, not pixel-exact.

## Status

| Part | File | State |
|---|---|---|
| Scene parsing, CLI, saving | `ray_tracer.py` | given in the skeleton |
| Camera frame + one ray per pixel | `camera.py` | done, tested |
| Ray–sphere / plane / cube intersection | `surfaces/*.py` | done, tested |
| Nearest hit over all surfaces | `geometry.py` | done, tested |
| Phong shading (diffuse + specular) | `shading.py` | done, tested |
| Hard + soft shadows | `shading.py` | done, tested |
| Reflection + transparency (recursive) | `shading.py` | **TODO** |
| Original scene (`original.txt` / `original.png`) | `scenes/` | **TODO** |
| Bonus: transparency in shadow rays, speed | | optional |

`main()` renders with full lighting and shadows. Reflection and transparency go in
`trace_rays` in `shading.py`, at the comment marked `STEP 5, 6`. For transparency, start the
continued ray at `point + 1e-5 * direction`: from the exact hit point, the far side of a sphere
is often missed. `python check_shading.py` checks the lighting and shadow numbers.

### What was done in the shading part

- Diffuse and specular colour (Phong), summed over the lights, with each light's specular intensity.
- Hard shadows when the scene asks for one shadow ray, soft shadows otherwise
  (`N x N` grid around the light, one random point per cell).
- `ray_tracer.py` now calls `trace_rays`, and creates the output folder if it is missing.
- `check_shading.py`: 6 checks with hand-computed values, all passing.
- `scenes/boxes.txt`: an extra test scene with two boxes and a sphere.

## How the code is organised

```
ray_tracer.py        parse scene -> build rays -> nearest_hit -> (shade) -> save
camera.py            Camera: forward / right / up frame, ray_directions(width, height)
geometry.py          nearest_hit(origins, directions, surfaces), EPSILON
surfaces/sphere.py   Sphere.intersect, Sphere.normal_at
surfaces/infinite_plane.py
surfaces/cube.py     axis-aligned box, slab method
shading.py           trace_rays -> local_color -> light_factor -> reaches
check_shading.py     small checks with hand-computed values
material.py, light.py, scene_settings.py   plain data holders from the skeleton
```

In `main()` the parsed objects are split into three lists: `materials`, `surfaces`, `lights`.
A surface's `material_index` is **1-based** (as in the scene file), so the material is
`materials[surface.material_index - 1]`.

## Conventions everyone must follow

These are the decisions that make the pieces fit together. Please do not change them
without telling the others.

1. **Everything is vectorised over rays.** A "ray" is never a single vector. Functions take
   `origins` and `directions` of shape `(N, 3)` and return arrays of length `N`.
   No Python loop over pixels anywhere. This is what makes the renderer fast enough
   (and is the basis for the speed bonus).

2. **Directions are unit length.** `camera.ray_directions` already normalises.
   Any new ray you build (shadow, reflection, refraction) must be normalised before
   calling `nearest_hit`. The sphere intersection assumes it.

3. **Miss = `np.inf`.** Every `intersect` returns `t` with `np.inf` where the ray misses.
   `nearest_hit` returns `idx == -1` for rays that hit nothing.

4. **Self-intersection is handled by `EPSILON = 1e-6`** in `geometry.py`:
   any `t <= EPSILON` is treated as a miss. So you can shoot a shadow / reflection ray
   directly from a hit point without offsetting it. The exception is a transparency ray, which
   continues through the surface: start it at `point + 1e-5 * direction`.
   If you see speckled shadows, `EPSILON` is the first thing to look at.

5. **Camera handedness.** `right = cross(up, forward)`. This order was chosen so that
   `pool.txt` matches `pool_reference.png` (world +x appears on the **left** of the image).
   Do not flip it.

6. **Colours are floats in [0, 1]** until the very end. `main()` clips and multiplies by 255
   once, just before saving. Image row 0 is the top.

7. **Scene file quirks.** `pln` normals in the file need not be unit length; `InfinitePlane`
   normalises the normal and rescales the offset accordingly. `box` edges are axis aligned.

## What `nearest_hit` gives you

```python
t, idx, points, normals = nearest_hit(origins, directions, surfaces)
# t       (N,)    distance along each ray, inf if nothing hit
# idx     (N,)    index into `surfaces`, -1 if nothing hit
# points  (N, 3)  hit points (garbage where idx == -1)
# normals (N, 3)  unit outward normals at the hit points
```

Material of each hit: `mat_idx = np.array([s.material_index for s in surfaces])[idx]`
(mask out `idx == -1` first).

## Steps

Steps 1-4 are done, in `shading.py`. Steps 5-8 are what is left.

1. **Diffuse (done, `local_color`).** Per light: `max(N·L, 0) * diffuse * light_color`,
   summed over the lights.
2. **Specular (done, `local_color`).** Adds
   `max(R·V, 0) ** shininess * specular * light_color * light.specular_intensity`
   with `R = 2 (N·L) N - L`. No highlight where the light is behind the surface.
3. **Hard shadows (done, `light_factor` and `reaches`).** When the scene asks for one shadow ray,
   it goes to the light centre. A surface blocks it only if it is closer than the light;
   a blocked light is multiplied by `(1 - shadow_intensity)`.
4. **Soft shadows (done, `light_factor`, spec section 7).** `N x N` grid on the plane
   perpendicular to the light direction, one random point per cell, fraction of rays that get through:
   `(1 - shadow_intensity) + shadow_intensity * fraction`.
   This is the slowest step: `N^2` extra rays per light per hit.
5. **Reflection.** For rays that hit a material with non-zero reflection colour, build
   the reflected ray and recurse on **the subset** of rays (boolean mask), up to
   `scene_settings.max_recursions`. Add `reflection_color * recursive_color`.
6. **Transparency.** Continue the same ray past the surface, starting at
   `point + 1e-5 * direction` (not at the hit point itself), recurse, then combine (spec 6.2):
   `bg * T + (diffuse + specular) * (1 - T) + reflection`.
   Note: light intensity (shadows) applies to diffuse + specular only, not to reflection
   or to what is seen through the surface.
7. **Original scene.** Write `scenes/original.txt` and render it to `original.png`.
8. **Submission zip**, see the end of this file.

## Testing tips

- If the geometry looks wrong, colour the image by normals, `(normals + 1) / 2`, or by `idx`
  instead of calling `trace_rays` in `main()`: problems show immediately.
- Write tiny scenes: one sphere + one light, then add a plane, then a cube.
  A scene file is one line per object (see `scenes/pool.txt`, the format is in spec section 9).
- Compare against `scenes/pool_reference.png` after every step.
- Render small while developing: `--width 150 --height 150` is ~10x faster.

## Submission

Zip named `ex2_<id1>_<id2>.zip` containing all Python files, `pool.png`,
`original.txt`, `original.png`. Do not include `__pycache__` or debug renders.
