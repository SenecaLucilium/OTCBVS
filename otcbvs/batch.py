import hashlib
import json
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import __version__ as pillow_version

from .dataset import Dataset, annotation_path, save_sample, write_classes
from .model import FrameKey
from .pipeline import Augmenter, Plan, Resources, checked_seed, drop_statistics, frame_seed, rekey

Progress = Callable[[int, int, str], None]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


@contextmanager
def output_directory(destination: Path):
    destination = destination.resolve()
    if destination.exists():
        raise ValueError(f"Папка результата уже существует: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".otcbvs-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir()
        yield staging
        if destination.exists():
            raise ValueError(f"Папка результата уже существует: {destination}")
        staging.rename(destination)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_digest(root: Path, paths: set[Path]) -> dict[str, str | None]:
    return {path.relative_to(root).as_posix(): sha256(path) if path.is_file() else None for path in sorted(paths)}


def source_digest(dataset: Dataset, source: str, resources: Resources, cache: dict[str, dict]) -> dict:
    roles = {"source": (source,), "references": resources.reference_ids, "donor": (resources.donor_id,) if resources.donor_id else ()}
    result = {}
    for role, pair_ids in roles.items():
        for pair_id in pair_ids:
            if pair_id not in cache:
                files = dataset.frames[pair_id]
                cache[pair_id] = relative_digest(dataset.root, set(files.images.values()) | set(files.annotations.values()))
        result[role] = {pair_id: cache[pair_id] for pair_id in pair_ids}
    return result


def result_digest(root: Path, sample) -> dict:
    paths = set()
    for modality in sample.images:
        paths.add(root / sample.key.sequence / "images" / modality / f"{sample.key.frame}.png")
        paths.add(annotation_path(root, sample.key, modality))
    return relative_digest(root, paths)


def run_batch(dataset: Dataset, destination: Path, plan: Plan, seed: int, copies: int = 1, progress: Progress | None = None) -> dict:
    plan = plan.resolved()
    checked_seed(seed)
    if not 1 <= copies <= 9999:
        raise ValueError("Количество копий должно быть от 1 до 9999")
    if destination.resolve().is_relative_to(dataset.root):
        raise ValueError("Папка результата должна быть за пределами исходного датасета")
    augmenter = Augmenter(dataset)
    manifest = {"schema_version": 1, "runtime": {"numpy": np.__version__, "pillow": pillow_version}, "seed": seed, "classes": dataset.classes, "plan": asdict(plan), "records": []}
    cache = {}
    total = len(dataset.frames) * copies
    with output_directory(destination) as staging:
        write_classes(staging, dataset.classes)
        for index, pair_id in enumerate(dataset.frames):
            for copy in range(1, copies + 1):
                seed_for_frame = frame_seed(seed, index, copy)
                generated = augmenter.run(pair_id, plan, seed_for_frame)
                source_key = generated.sample.key
                target_key = FrameKey(source_key.sequence, f"{source_key.frame}__aug{copy:03}")
                sample = rekey(generated.sample, target_key)
                error = save_sample(staging, sample, dataset.classes)
                record = {
                    "source": pair_id,
                    "output": target_key.pair_id,
                    "seed": seed_for_frame,
                    "resources": asdict(generated.resources),
                    "events": generated.events,
                    "max_coordinate_error_px": error,
                    "input_files": source_digest(dataset, pair_id, generated.resources, cache),
                    "output_files": result_digest(staging, sample),
                }
                manifest["records"].append(record)
                if progress is not None:
                    progress(index * copies + copy, total, target_key.pair_id)
        events = [event for record in manifest["records"] for event in record["events"]]
        max_error = max(record["max_coordinate_error_px"] for record in manifest["records"])
        manifest["summary"] = {**drop_statistics(events), "frames": total, "max_coordinate_error_px": max_error}
        write_json(staging / "manifest.json", manifest)
    return manifest["summary"]


def replay(dataset: Dataset, manifest_path: Path, output_id: str, destination: Path) -> dict:
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != 1:
        raise ValueError("Неподдерживаемая версия манифеста")
    if tuple(manifest["classes"]) != dataset.classes:
        raise ValueError("Список классов отличается от исходного запуска")
    record = next((item for item in manifest["records"] if item["output"] == output_id), None)
    if record is None:
        raise ValueError(f"В манифесте нет кадра {output_id}")
    if destination.resolve().is_relative_to(dataset.root):
        raise ValueError("Папка результата должна быть за пределами исходного датасета")
    resources = Resources(tuple(record["resources"]["reference_ids"]), record["resources"]["donor_id"])
    if source_digest(dataset, record["source"], resources, {}) != record["input_files"]:
        raise ValueError("Исходные файлы не совпадают с манифестом")
    generated = Augmenter(dataset).run(record["source"], Plan.from_dict(manifest["plan"]), record["seed"], resources)
    sample = rekey(generated.sample, FrameKey.parse(output_id))
    with output_directory(destination) as staging:
        write_classes(staging, dataset.classes)
        save_sample(staging, sample, dataset.classes)
        if result_digest(staging, sample) != record["output_files"]:
            raise ValueError("Полученные файлы не совпали с манифестом. Проверьте версии программы, NumPy и Pillow")
    return record
