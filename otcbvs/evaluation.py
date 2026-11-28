from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import numpy as np

from .batch import write_json
from .dataset import Dataset
from .detector import LinearDetector, anchor_shapes
from .export import decode_annotations, encode_annotations, read_annotations, verify_roundtrip, write_annotations
from .metrics import calculate, metric_differences
from .model import Annotation, Sample
from .pipeline import Augmenter, checked_seed, frame_seed, profile

ROUNDTRIP_LIMIT_PP = 0.5


def split_sequences(dataset: Dataset, annotations: dict[str, tuple[Annotation, ...]], seed: int, test_sequences: tuple[str, ...]) -> tuple[list[str], list[str]]:
    sequence_labels = {}
    for pair_id, items in annotations.items():
        labels = sequence_labels.setdefault(dataset.frames[pair_id].key.sequence, set())
        labels.update(item.label for item in items)
    sequence_names = sorted(sequence_labels)
    if len(sequence_names) < 2:
        raise ValueError("Для оценки нужны минимум две последовательности с ИК-разметкой")
    if test_sequences:
        selected = set(test_sequences)
        if not selected <= sequence_labels.keys() or selected == set(sequence_names):
            raise ValueError("Укажите существующие тестовые последовательности, оставив хотя бы одну для обучения")
    else:
        rng = np.random.default_rng(seed)
        count = max(1, round(0.25 * len(sequence_names)))
        classes = set(dataset.classes)
        best_score = (-1, -1, -1)
        selected = set()
        for _ in range(128):
            indices = rng.choice(len(sequence_names), count, replace=False)
            trial = {sequence_names[index] for index in indices}
            train_labels = set().union(*(sequence_labels[name] for name in sequence_names if name not in trial))
            test_labels = set().union(*(sequence_labels[name] for name in trial))
            score = (int(bool(train_labels and test_labels)), len(train_labels & classes), len(train_labels & test_labels))
            if score > best_score:
                selected, best_score = trial, score
    train = [pair_id for pair_id in annotations if dataset.frames[pair_id].key.sequence not in selected]
    test = [pair_id for pair_id in annotations if dataset.frames[pair_id].key.sequence in selected]
    if not any(annotations[key] for key in train) or not any(annotations[key] for key in test):
        raise ValueError("В обучающих и тестовых последовательностях нужны кадры с объектами")
    return train, test


def roundtrip_test_annotations(samples: Iterable[Sample], classes: tuple[str, ...]) -> tuple[dict, float]:
    maximum = 0.0
    truth = {}
    with TemporaryDirectory(prefix="otcbvs-evaluation-") as temporary:
        root = Path(temporary)
        for index, sample in enumerate(samples):
            for modality, items in sample.annotations.items():
                if items is None:
                    continue
                path = root / modality / f"{index}.txt"
                maximum = max(maximum, write_annotations(path, sample.key, modality, items))
                restored = read_annotations(path, sample.key, modality)
                for item in restored:
                    if item.label not in classes:
                        raise ValueError(f"Неизвестный класс в файле {path}")
                    item.box.validate(*sample.size)
                if modality == "ir":
                    truth[sample.key.pair_id] = restored
    return truth, maximum


def evaluate(dataset: Dataset, seed: int, copies: int = 1, test_sequences: tuple[str, ...] = (), progress: Callable[[str], None] | None = None) -> dict:
    checked_seed(seed)
    if not 1 <= copies <= 20:
        raise ValueError("Число копий для эксперимента должно быть от 1 до 20")
    labeled = {pair_id: read_annotations(files.annotations["ir"], files.key, "ir") for pair_id, files in dataset.frames.items() if files.annotations["ir"].is_file()}
    train_ids, test_ids = split_sequences(dataset, labeled, seed, test_sequences)
    shapes = anchor_shapes((dataset.load(pair_id) for pair_id in train_ids), dataset.classes)
    truth = {pair_id: labeled[pair_id] for pair_id in test_ids}
    restored, error = roundtrip_test_annotations((dataset.load(pair_id) for pair_id in test_ids), dataset.classes)
    augmenter = Augmenter(dataset, tuple(train_ids))
    report = {
        "detector": "NumPy sliding window, intensity and gradient features, weighted ridge classifier",
        "metric_protocol": {"recall_iou": 0.5, "max_detections_per_class_per_frame": 100, "size_area_px": [1024, 9216], "roundtrip_limit_percentage_points": ROUNDTRIP_LIMIT_PP},
        "seed": seed,
        "copies_per_training_frame": copies,
        "classes": dataset.classes,
        "train_sequences": sorted({dataset.frames[pair_id].key.sequence for pair_id in train_ids}),
        "test_sequences": sorted({dataset.frames[pair_id].key.sequence for pair_id in test_ids}),
        "train_frames": len(train_ids),
        "test_frames": len(test_ids),
        "unannotated_ir_frames_excluded": len(dataset.frames) - len(labeled),
        "max_coordinate_error_px": error,
        "modes": {},
    }
    for mode in ("none", "geometry", "full"):
        if progress is not None:
            progress(mode)
        plan = profile(mode).resolved()
        statistics = {"augmented": 0, "considered": 0, "dropped": 0, "coordinate_error": 0.0}

        def training_samples():
            for index, pair_id in enumerate(train_ids):
                yield dataset.load(pair_id)
                if mode == "none":
                    continue
                for copy in range(1, copies + 1):
                    generated = augmenter.run(pair_id, plan, frame_seed(seed, index, copy))
                    sample = generated.sample
                    for event in generated.events:
                        statistics["considered"] += event["considered"]
                        statistics["dropped"] += event["dropped"]
                    if sample.annotations["ir"] is None:
                        continue
                    for modality, items in sample.annotations.items():
                        if items is not None:
                            restored_items = decode_annotations(encode_annotations(items), sample.key, modality)
                            error = verify_roundtrip(items, restored_items)
                            statistics["coordinate_error"] = max(statistics["coordinate_error"], error)
                            sample.annotations[modality] = restored_items
                    sample.validate(dataset.classes)
                    statistics["augmented"] += 1
                    yield sample

        detector = LinearDetector(dataset.classes, shapes)
        detector.fit(training_samples(), seed)
        detections = [item for pair_id in test_ids for item in detector.predict(dataset.load(pair_id))]
        metrics = calculate(detections, truth, dataset.classes)
        roundtrip_metrics = calculate(detections, restored, dataset.classes)
        changes = metric_differences(metrics, roundtrip_metrics)
        difference = max(changes.values(), default=0.0)
        considered, dropped = statistics["considered"], statistics["dropped"]
        report["modes"][mode] = {
            "augmented_frames": statistics["augmented"],
            "max_training_coordinate_error_px": statistics["coordinate_error"],
            "discarded_boxes": {"considered": considered, "dropped": dropped, "drop_fraction": dropped / considered if considered else 0.0},
            "metrics": metrics,
            "metrics_after_annotation_roundtrip": roundtrip_metrics,
            "max_metric_difference_percentage_points": difference,
            "roundtrip_passed": difference <= ROUNDTRIP_LIMIT_PP,
        }
    report["roundtrip_passed"] = all(result["roundtrip_passed"] for result in report["modes"].values())
    return report


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
