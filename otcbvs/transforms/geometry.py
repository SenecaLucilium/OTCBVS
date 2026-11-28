from dataclasses import replace
from math import cos, radians, sin, tan

import numpy as np

from ..model import Box, Sample
from .base import Outcome, Parameter, Transform
from .pixels import byte


def translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=float)


def around_center(matrix: np.ndarray, width: int, height: int) -> np.ndarray:
    return translation(width / 2, height / 2) @ matrix @ translation(-width / 2, -height / 2)


def warp(image: np.ndarray, inverse: np.ndarray, source_grid: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    sx, sy = (inverse @ source_grid)[:2].reshape(2, height, width)
    valid = (sx >= 0) & (sx <= width) & (sy >= 0) & (sy <= height)
    sx = (sx - 0.5).clip(0, width - 1)
    sy = (sy - 0.5).clip(0, height - 1)
    left, top = sx.astype(int), sy.astype(int)
    right = np.minimum(left + 1, width - 1)
    bottom = np.minimum(top + 1, height - 1)
    dx, dy = sx - left, sy - top
    if image.ndim == 3:
        dx, dy, valid = dx[..., None], dy[..., None], valid[..., None]
    upper = (1 - dx) * image[top, left] + dx * image[top, right]
    lower = (1 - dx) * image[bottom, left] + dx * image[bottom, right]
    return byte(np.where(valid, (1 - dy) * upper + dy * lower, 0))


def clip_edge(points: list[np.ndarray], axis: int, edge: float, direction: int) -> list[np.ndarray]:
    if not points:
        return []
    clipped = []
    previous = points[-1]
    previous_inside = direction * (previous[axis] - edge) >= 0
    for current in points:
        inside = direction * (current[axis] - edge) >= 0
        if inside != previous_inside:
            fraction = (edge - previous[axis]) / (current[axis] - previous[axis])
            crossing = previous + fraction * (current - previous)
            crossing[axis] = edge
            clipped.append(crossing)
        if inside:
            clipped.append(current)
        previous, previous_inside = current, inside
    return clipped


def polygon_area(points: np.ndarray) -> float:
    x, y = points.T
    return float(abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2)


def project_box(box: Box, matrix: np.ndarray, width: int, height: int, context) -> tuple[Box | None, bool]:
    x1, y1, x2, y2 = box.coordinates
    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]])
    polygon = (corners @ matrix.T)[:, :2]
    points = list(polygon)
    for axis, edge, direction in ((0, 0, 1), (0, width, -1), (1, 0, 1), (1, height, -1)):
        points = clip_edge(points, axis, edge, direction)
    if len(points) < 3:
        return None, False
    visible_points = np.asarray(points)
    area = polygon_area(visible_points)
    visibility = area / polygon_area(polygon)
    if area <= 0 or area < context.min_area or visibility < context.min_visibility:
        return None, False
    minimum = visible_points.min(axis=0)
    maximum = visible_points.max(axis=0)
    return Box(*minimum, *maximum), visibility < 1 - 1e-9


class Geometry(Transform):
    box_effect = "Пересчёт, обрезка и отбрасывание по площади и видимости"

    def matrix(self, width, height, settings, rng):
        raise NotImplementedError

    def apply(self, sample, settings, rng, context):
        width, height = sample.size
        matrix = self.matrix(width, height, settings, rng)
        yy, xx = np.indices((height, width), dtype=float)
        grid = np.stack((xx.ravel() + 0.5, yy.ravel() + 0.5, np.ones(width * height)))
        inverse = np.linalg.inv(matrix)
        images = {modality: warp(image, inverse, grid) for modality, image in sample.images.items()}
        annotations = {}
        considered = dropped = 0
        for modality, items in sample.annotations.items():
            if items is None:
                annotations[modality] = None
                continue
            retained = []
            for item in items:
                considered += 1
                projected, truncated = project_box(item.box, matrix, width, height, context)
                if projected is None:
                    dropped += 1
                else:
                    retained.append(replace(item, box=projected, truncated=item.truncated or truncated))
            annotations[modality] = tuple(retained)
        return Outcome(Sample(sample.key, images, annotations), tuple(images), considered, dropped)


class Rotation(Geometry):
    name = "rotate"
    label = "Поворот"
    probability = 0.12
    parameters = (Parameter("angle", "Угол, °", 8.0, -25, 25),)

    def matrix(self, width, height, settings, rng):
        angle = radians(settings["angle"])
        matrix = np.array([[cos(angle), sin(angle), 0], [-sin(angle), cos(angle), 0], [0, 0, 1]])
        return around_center(matrix, width, height)


class Scaling(Geometry):
    name = "scale"
    label = "Масштабирование"
    probability = 0.13
    parameters = (Parameter("factor", "Масштаб", 1.12, 0.7, 1.3),)

    def matrix(self, width, height, settings, rng):
        factor = settings["factor"]
        return around_center(np.diag([factor, factor, 1]), width, height)


class Translation(Geometry):
    name = "translate"
    label = "Перенос"
    probability = 0.13
    parameters = (Parameter("x_fraction", "Доля ширины", 0.06, -0.2, 0.2), Parameter("y_fraction", "Доля высоты", -0.03, -0.2, 0.2))

    def matrix(self, width, height, settings, rng):
        return translation(width * settings["x_fraction"], height * settings["y_fraction"])


class HorizontalFlip(Geometry):
    name = "flip_horizontal"
    label = "Отражение по горизонтали"
    probability = 0.23

    def matrix(self, width, height, settings, rng):
        return np.array([[-1, 0, width], [0, 1, 0], [0, 0, 1]], dtype=float)


class VerticalFlip(Geometry):
    name = "flip_vertical"
    label = "Отражение по вертикали"
    probability = 0.03

    def matrix(self, width, height, settings, rng):
        return np.array([[1, 0, 0], [0, -1, height], [0, 0, 1]], dtype=float)


class Shear(Geometry):
    name = "shear"
    label = "Скос"
    probability = 0.06
    parameters = (Parameter("angle", "Угол, °", 6.0, -20, 20), Parameter("axis", "Ось", "x", choices=("x", "y")))

    def matrix(self, width, height, settings, rng):
        matrix = np.eye(3)
        axis = int(settings["axis"] == "y")
        matrix[axis, 1 - axis] = tan(radians(settings["angle"]))
        return around_center(matrix, width, height)


class CropResize(Geometry):
    name = "crop_resize"
    label = "Кадрирование с приведением размера"
    probability = 0.09
    parameters = (Parameter("fraction", "Доля сохраняемого кадра", 0.85, 0.6, 0.98),)

    def matrix(self, width, height, settings, rng):
        fraction = settings["fraction"]
        left, top = rng.uniform(0, 1 - fraction, 2) * (width, height)
        return np.diag([1 / fraction, 1 / fraction, 1]) @ translation(-left, -top)
