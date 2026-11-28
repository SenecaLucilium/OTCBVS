from dataclasses import replace
from math import ceil, floor

import numpy as np

from ..model import Box, Sample
from .base import Outcome, Parameter, Transform
from .pixels import byte, luma


def patch_regions(width: int, height: int, size: int, mode: str, rng: np.random.Generator) -> list[tuple[int, int, int, int]]:
    patch_width = min(width, size)
    patch_height = min(height, size)
    if mode == "random":
        left = int(rng.integers(width - patch_width + 1))
        top = int(rng.integers(height - patch_height + 1))
        return [(left, top, left + patch_width, top + patch_height)]
    phase = int(rng.integers(2))
    columns = width // patch_width
    rows = height // patch_height
    start_x = (width - columns * patch_width) // 2
    start_y = (height - rows * patch_height) // 2
    return [(x, y, x + patch_width, y + patch_height) for row, y in enumerate(range(start_y, start_y + rows * patch_height, patch_height)) for column, x in enumerate(range(start_x, start_x + columns * patch_width, patch_width)) if (row + column) % 2 == phase or rows * columns == 1]


def alpha_mask(width: int, height: int, patches: list[tuple[int, int, int, int]], border: int) -> np.ndarray:
    alpha = np.zeros((height, width))
    for x1, y1, x2, y2 in patches:
        patch_width, patch_height = x2 - x1, y2 - y1
        limit = min(border, patch_width / 2, patch_height / 2)
        x = np.arange(patch_width) + 0.5
        y = np.arange(patch_height) + 0.5
        distance = np.minimum(np.minimum(x, patch_width - x)[None, :], np.minimum(y, patch_height - y)[:, None])
        alpha[y1:y2, x1:x2] = np.minimum(distance / limit, 1)
    return alpha


def weighted_area(box: Box, mask: np.ndarray) -> float:
    x = np.arange(floor(box.x1), ceil(box.x2))
    y = np.arange(floor(box.y1), ceil(box.y2))
    wx = np.minimum(x + 1, box.x2) - np.maximum(x, box.x1)
    wy = np.minimum(y + 1, box.y2) - np.maximum(y, box.y1)
    return float(wy @ mask[np.ix_(y, x)] @ wx)


def blend(base: np.ndarray, donor: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    if base.ndim == 2 and donor.ndim == 3:
        donor = luma(donor)
    if base.ndim == 3:
        alpha = alpha[..., None]
        if donor.ndim == 2:
            donor = donor[..., None]
    return byte(alpha * donor + (1 - alpha) * base)


def mix_annotations(sample: Sample, donor: Sample, modality: str, alpha: np.ndarray, patches: list[Box], context) -> tuple[tuple | None, int, int]:
    base_items, donor_items = sample.annotations[modality], donor.annotations[modality]
    if base_items is None or donor_items is None:
        return None, 0, 0
    kept = []
    covered = 1 - alpha
    considered = 0
    for item in base_items:
        visible = weighted_area(item.box, covered)
        if visible >= context.min_area and visible / item.box.area >= context.min_visibility:
            kept.append(replace(item, occluded=item.occluded or visible < item.box.area - 1e-9))
        considered += 1
    for item in donor_items:
        visible = weighted_area(item.box, alpha)
        if visible <= 0:
            continue
        considered += 1
        if visible < context.min_area or visible / item.box.area < context.min_visibility:
            continue
        intersections = [item.box.intersection(patch) for patch in patches]
        fragments = [box for box in intersections if box.area > 0]
        box = Box(min(part.x1 for part in fragments), min(part.y1 for part in fragments), max(part.x2 for part in fragments), max(part.y2 for part in fragments))
        track_id = f"{donor.key.sequence}:{item.track_id}" if item.track_id is not None else None
        kept.append(replace(item, pair_id=sample.key.pair_id, box=box, track_id=track_id, truncated=item.truncated or box != item.box, occluded=item.occluded or visible < box.area - 1e-9))
    return tuple(kept), considered, considered - len(kept)


class PatchBlend(Transform):
    name = "patch_blend"
    label = "Смешение патчами с α-переходом"
    probability = 0.15
    box_effect = "Обновление видимости и окклюзии, перенос рамок донора"

    parameters = (Parameter("size", "Размер патча, px", 48, 32, 80), Parameter("border", "Граница перехода, px", 6, 1, 40), Parameter("mode", "Локализация", "random", choices=("random", "checkerboard")))

    def apply(self, sample, settings, rng, context):
        donor = context.donor
        if donor is None or donor.size != sample.size or not sample.images.keys() <= donor.images.keys():
            return Outcome(sample, note="Нужен другой кадр того же размера и с теми же модальностями")
        width, height = sample.size
        if min(width, height) < 32:
            return Outcome(sample, note="Размер кадра меньше минимального патча 32 px")
        regions = patch_regions(width, height, settings["size"], settings["mode"], rng)
        alpha = alpha_mask(width, height, regions, settings["border"])
        patches = [Box(*region) for region in regions]
        images = {}
        annotations = {}
        considered = dropped = 0
        for modality, image in sample.images.items():
            images[modality] = blend(image, donor.images[modality], alpha)
            items, count, discarded = mix_annotations(sample, donor, modality, alpha, patches, context)
            annotations[modality] = items
            considered += count
            dropped += discarded
        note = "Разметка отсутствует у исходного кадра или донора" if any(items is None for items in annotations.values()) else ""
        return Outcome(Sample(sample.key, images, annotations), tuple(images), considered, dropped, note)
