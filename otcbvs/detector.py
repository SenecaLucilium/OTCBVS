from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .model import Box, Sample
from .transforms.pixels import luma


@dataclass(frozen=True)
class Detection:
    frame: str
    label: str
    box: Box
    score: float


def window_array(boxes: list[Box]) -> np.ndarray:
    return np.asarray([box.coordinates for box in boxes], dtype=float).reshape(-1, 4)


def overlaps(windows: np.ndarray, targets: np.ndarray) -> np.ndarray:
    minimum = np.maximum(windows[:, None, :2], targets[None, :, :2])
    maximum = np.minimum(windows[:, None, 2:], targets[None, :, 2:])
    intersect = np.maximum(maximum - minimum, 0).prod(axis=2)
    window_area = (windows[:, 2:] - windows[:, :2]).prod(axis=1)
    target_area = (targets[:, 2:] - targets[:, :2]).prod(axis=1)
    return intersect / (window_area[:, None] + target_area[None, :] - intersect)


def anchor_shapes(samples: Iterable[Sample], classes: tuple[str, ...]) -> tuple[tuple[float, float], ...]:
    by_class = {label: [] for label in classes}
    for sample in samples:
        width, height = sample.size
        for item in sample.annotations["ir"] or ():
            box = item.box
            by_class[item.label].append(((box.x2 - box.x1) / width, (box.y2 - box.y1) / height))
    anchors = set()
    for dimensions in by_class.values():
        if dimensions:
            ordered = sorted(dimensions, key=lambda size: size[0] * size[1])
            for fraction in (0.15, 0.5, 0.85):
                width, height = ordered[round(fraction * (len(ordered) - 1))]
                for scale in (0.8, 1.0, 1.2):
                    anchors.add((round(width * scale, 3), round(height * scale, 3)))
    if not anchors:
        raise ValueError("В обучающей выборке отсутствуют размеченные объекты")
    return tuple(sorted(anchors))


def grid_positions(limit: int, stride: int) -> np.ndarray:
    return np.unique(np.r_[np.arange(0, limit + 1, stride), limit])


def proposals(width: int, height: int, shapes: tuple[tuple[float, float], ...]) -> np.ndarray:
    sizes = {(min(width, max(4, round(w * width))), min(height, max(4, round(h * height)))) for w, h in shapes}
    boxes = []
    for w, h in sorted(sizes):
        xs = grid_positions(width - w, max(3, round(w * 0.25)))
        ys = grid_positions(height - h, max(3, round(h * 0.25)))
        x, y = np.meshgrid(xs, ys)
        boxes.append(np.column_stack((x.ravel(), y.ravel(), x.ravel() + w, y.ravel() + h)))
    return np.concatenate(boxes)


def integral_features(sample: Sample) -> np.ndarray:
    gray = [sample.images["ir"].astype(float) / 255]
    gray.append(luma(sample.images["rgb"]) / 255 if "rgb" in sample.images else np.zeros_like(gray[0]))
    maps = []
    for image in gray:
        dx = np.abs(np.diff(image, axis=1, append=image[:, -1:]))
        dy = np.abs(np.diff(image, axis=0, append=image[-1:, :]))
        maps.extend((image, dx, dy))
    values = np.stack(maps, axis=-1)
    return np.pad(values, ((1, 0), (1, 0), (0, 0))).cumsum(axis=0).cumsum(axis=1)


def window_features(integrals: np.ndarray, windows: np.ndarray) -> np.ndarray:
    xs = np.rint(windows[:, 0, None] + (windows[:, 2] - windows[:, 0])[:, None] * np.linspace(0, 1, 5)).astype(int)
    ys = np.rint(windows[:, 1, None] + (windows[:, 3] - windows[:, 1])[:, None] * np.linspace(0, 1, 5)).astype(int)
    a = integrals[ys[:, :-1, None], xs[:, None, :-1]]
    b = integrals[ys[:, 1:, None], xs[:, None, 1:]]
    c = integrals[ys[:, :-1, None], xs[:, None, 1:]]
    d = integrals[ys[:, 1:, None], xs[:, None, :-1]]
    area = np.diff(ys, axis=1)[:, :, None] * np.diff(xs, axis=1)[:, None, :]
    means = (a + b - c - d) / np.maximum(area[..., None], 1)
    center = means.mean(axis=(1, 2))
    means[..., 0] -= center[:, None, None, 0]
    means[..., 3] -= center[:, None, None, 3]
    return np.column_stack((means.reshape(len(windows), -1), center))


def nms(windows: np.ndarray, scores: np.ndarray, limit: int = 100) -> list[int]:
    remaining = np.argsort(-scores, kind="stable")[:400]
    kept = []
    while len(remaining) and len(kept) < limit:
        best, remaining = int(remaining[0]), remaining[1:]
        kept.append(best)
        if len(remaining):
            remaining = remaining[overlaps(windows[remaining], windows[[best]])[:, 0] <= 0.45]
    return kept


class LinearDetector:
    def __init__(self, sample_labels: tuple[str, ...], shapes: tuple[tuple[float, float], ...]):
        self.labels = sample_labels
        self.shapes = shapes
        self.window_cache = {}

    def windows(self, sample: Sample) -> np.ndarray:
        if sample.size not in self.window_cache:
            self.window_cache[sample.size] = proposals(*sample.size, self.shapes)
        return self.window_cache[sample.size]

    def training_windows(self, sample: Sample, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        items = sample.annotations["ir"] or ()
        windows = self.windows(sample)
        positives = window_array([item.box for item in items])
        labels = [self.labels.index(item.label) + 1 for item in items]
        if items:
            iou = overlaps(windows, positives)
            match = np.argmax(iou, axis=1)
            maximum = np.max(iou, axis=1)
            background = np.flatnonzero(maximum < 0.2)
            indices = np.flatnonzero(maximum >= 0.55)
            indices = rng.choice(indices, size=min(len(indices), 56), replace=False)
            positives = np.concatenate((positives, windows[indices]))
            labels.extend(self.labels.index(items[index].label) + 1 for index in match[indices])
        else:
            background = np.arange(len(windows))
        negative = rng.choice(background, size=min(len(background), 40), replace=False)
        labels.extend([0] * len(negative))
        return np.concatenate((positives, windows[negative])), np.asarray(labels)

    def fit(self, samples: Iterable[Sample], seed: int) -> None:
        rng = np.random.default_rng(seed)
        moments = {}
        for sample in samples:
            windows, labels = self.training_windows(sample, rng)
            features = window_features(integral_features(sample), windows)
            features = np.column_stack((features, np.ones(len(features))))
            for label in np.unique(labels):
                rows = features[labels == label]
                gram = rows.T @ rows
                if label in moments:
                    moments[label] += gram
                else:
                    moments[label] = gram
        if not any(moments):
            raise ValueError("Для обучения детектора нужны эталонные рамки")
        if 0 not in moments:
            raise ValueError("Для обучения детектора нужны фоновые окна или пустые кадры")
        self.active = tuple(sorted(label for label in moments if label))
        overall = sum(moments.values())
        count = overall[-1, -1]
        self.mean = overall[:-1, -1] / count
        variance = np.diag(overall)[:-1] / count - self.mean ** 2
        self.std = np.maximum(np.sqrt(np.maximum(variance, 0)), 0.015)
        standardize = np.diag(np.r_[1 / self.std, 1])
        standardize[-1, :-1] = -self.mean / self.std
        balanced = {label: gram / (gram[-1, -1] * len(moments)) for label, gram in moments.items()}
        predictors = standardize.T @ sum(balanced.values()) @ standardize
        targets = np.zeros((len(self.mean) + 1, len(self.labels) + 1))
        for label, gram in balanced.items():
            targets[:, label] = standardize.T @ gram[:, -1]
        regularizer = np.diag(np.r_[np.full(len(self.mean), 0.035), 0])
        self.coefficients = np.linalg.solve(predictors + regularizer, targets)

    def predict(self, sample: Sample) -> list[Detection]:
        windows = self.windows(sample)
        integrals = integral_features(sample)
        scores = []
        for offset in range(0, len(windows), 2048):
            features = window_features(integrals, windows[offset:offset + 2048])
            x = np.column_stack(((features - self.mean) / self.std, np.ones(len(features))))
            scores.append(x @ self.coefficients)
        scores = np.concatenate(scores)
        detections = []
        for index in self.active:
            margin = scores[:, index] - scores[:, 0]
            for item in nms(windows, margin):
                detections.append(Detection(sample.key.pair_id, self.labels[index - 1], Box(*windows[item]), float(margin[item])))
        return detections
