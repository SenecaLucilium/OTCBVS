from collections import Counter

import numpy as np

from .detector import Detection
from .model import Annotation

IOU_LEVELS = tuple(round(level, 2) for level in np.linspace(0.5, 0.95, 10))
SIZE_GROUPS = ("small", "medium", "large")


def size_group(area: float) -> str:
    if area < 32 ** 2:
        return "small"
    return "medium" if area < 96 ** 2 else "large"


def match(detections: list[Detection], truth: dict[str, tuple[Annotation, ...]], threshold: float) -> tuple[np.ndarray, Counter]:
    used = set()
    hits = np.zeros(len(detections), dtype=bool)
    groups = Counter()
    for index, detection in enumerate(detections):
        candidates = truth.get(detection.frame, ())
        best = -1
        overlap = threshold
        for position, item in enumerate(candidates):
            if (detection.frame, position) not in used:
                iou = item.box.iou(detection.box)
                if iou >= overlap:
                    best, overlap = position, iou
        if best >= 0:
            hits[index] = True
            used.add((detection.frame, best))
            groups[size_group(candidates[best].box.area)] += 1
    return hits, groups


def average_precision(hits: np.ndarray, positives: int) -> float:
    if not hits.size:
        return 0.0
    true_positives = np.cumsum(hits)
    recall = true_positives / positives
    precision = true_positives / np.arange(1, hits.size + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.r_[precision, 0.0][positions].mean())


def calculate(detections: list[Detection], truth: dict[str, tuple[Annotation, ...]], classes: tuple[str, ...]) -> dict:
    performances = {}
    global_support, global_hits = Counter(), Counter()
    for label in classes:
        by_frame = {frame: tuple(item for item in boxes if item.label == label) for frame, boxes in truth.items()}
        support = Counter(size_group(item.box.area) for boxes in by_frame.values() for item in boxes)
        total = sum(support.values())
        ordered = sorted((item for item in detections if item.label == label), key=lambda item: -item.score)
        aps = []
        recalled = Counter()
        if total:
            for level in IOU_LEVELS:
                hits, groups = match(ordered, by_frame, level)
                aps.append(average_precision(hits, total))
                if level == 0.5:
                    recalled = groups
        global_support.update(support)
        global_hits.update(recalled)
        performances[label] = {
            "objects": total,
            "AP@0.5": aps[0] if aps else None,
            "AP@0.5:0.95": float(np.mean(aps)) if aps else None,
            "recall": sum(recalled.values()) / total if total else None,
            "recall_by_size": {size: recalled[size] / support[size] if support[size] else None for size in SIZE_GROUPS},
        }
    present = [row for row in performances.values() if row["objects"]]
    return {
        "mAP@0.5": float(np.mean([row["AP@0.5"] for row in present])) if present else None,
        "mAP@0.5:0.95": float(np.mean([row["AP@0.5:0.95"] for row in present])) if present else None,
        "recall_by_class": {label: row["recall"] for label, row in performances.items()},
        "recall_by_size": {size: global_hits[size] / global_support[size] if global_support[size] else None for size in SIZE_GROUPS},
        "objects_by_size": {size: global_support[size] for size in SIZE_GROUPS},
        "classes": performances,
    }


def metric_differences(before: dict, after: dict, prefix: str = "") -> dict[str, float]:
    differences = {}
    for key, value in before.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            differences.update(metric_differences(value, after[key], name))
        elif isinstance(value, float):
            differences[name] = abs(value - after[key]) * 100
    return differences
