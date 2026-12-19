import argparse
from PIL import Image
import numpy as np

from camera import Camera
from light import Light
from material import Material
from scene_settings import SceneSettings
from surfaces.cube import Cube
from surfaces.infinite_plane import InfinitePlane
from surfaces.sphere import Sphere
from geometry import nearest_hit


def parse_scene_file(file_path):
    objects = []
    camera = None
    scene_settings = None
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            obj_type = parts[0]
            params = [float(p) for p in parts[1:]]
            if obj_type == "cam":
                camera = Camera(params[:3], params[3:6], params[6:9], params[9], params[10])
            elif obj_type == "set":
                scene_settings = SceneSettings(params[:3], params[3], params[4])
            elif obj_type == "mtl":
                material = Material(params[:3], params[3:6], params[6:9], params[9], params[10])
                objects.append(material)
            elif obj_type == "sph":
                sphere = Sphere(params[:3], params[3], int(params[4]))
                objects.append(sphere)
            elif obj_type == "pln":
                plane = InfinitePlane(params[:3], params[3], int(params[4]))
                objects.append(plane)
            elif obj_type == "box":
                cube = Cube(params[:3], params[3], int(params[4]))
                objects.append(cube)
            elif obj_type == "lgt":
                light = Light(params[:3], params[3:6], params[6], params[7], params[8])
                objects.append(light)
            else:
                raise ValueError("Unknown object type: {}".format(obj_type))
    return camera, scene_settings, objects


def save_image(image_array, output_path):
    image = Image.fromarray(np.uint8(image_array))

    # Save the image to a file
    image.save(output_path)


def main():
    parser = argparse.ArgumentParser(description='Python Ray Tracer')
    parser.add_argument('scene_file', type=str, help='Path to the scene file')
    parser.add_argument('output_image', type=str, help='Name of the output image file')
    parser.add_argument('--width', type=int, default=500, help='Image width')
    parser.add_argument('--height', type=int, default=500, help='Image height')
    args = parser.parse_args()

    # Parse the scene file
    camera, scene_settings, objects = parse_scene_file(args.scene_file)

    materials = [o for o in objects if isinstance(o, Material)]
    surfaces = [o for o in objects if isinstance(o, (Sphere, InfinitePlane, Cube))]
    lights = [o for o in objects if isinstance(o, Light)]

    # Primary rays: one unit direction per pixel, flattened to (N, 3)
    directions = camera.ray_directions(args.width, args.height).reshape(-1, 3)
    origins = np.broadcast_to(camera.position, directions.shape)

    t, idx, points, normals = nearest_hit(origins, directions, surfaces)

    # TODO: shade. Temporary debug output: normals as colors, background where no hit.
    bg = np.array(scene_settings.background_color, dtype=float)
    colors = np.where(idx[:, None] >= 0, (normals + 1) / 2, bg)
    image_array = np.clip(colors, 0, 1).reshape(args.height, args.width, 3) * 255

    # Save the output image
    save_image(image_array, args.output_image)


if __name__ == '__main__':
    main()
