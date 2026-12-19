import numpy as np


class Camera:
    def __init__(self, position, look_at, up_vector, screen_distance, screen_width):
        self.position = np.array(position, dtype=float)
        self.look_at = np.array(look_at, dtype=float)
        self.up_vector = np.array(up_vector, dtype=float)
        self.screen_distance = float(screen_distance)
        self.screen_width = float(screen_width)

        # Camera frame forward (d), right (r), corrected up (u)
        d = self.look_at - self.position
        self.forward = d / np.linalg.norm(d)
        # Order chosen to match the reference render (x grows to the left of the image)
        r = np.cross(self.up_vector, self.forward)
        self.right = r / np.linalg.norm(r)
        self.up = np.cross(self.forward, self.right)

        self.screen_center = self.position + self.screen_distance * self.forward

    def ray_directions(self, width, height):
        """Unit direction of the ray through the center of every pixel.
        Returns an array of shape (height, width, 3). Row 0 is the top of the image."""
        pixel_size = self.screen_width / width
        screen_height = pixel_size * height

        a = -self.screen_width / 2 + (np.arange(width) + 0.5) * pixel_size
        b = screen_height / 2 - (np.arange(height) + 0.5) * pixel_size

        points = (self.screen_center
                  + a[None, :, None] * self.right
                  + b[:, None, None] * self.up)
        directions = points - self.position
        return directions / np.linalg.norm(directions, axis=-1, keepdims=True)
