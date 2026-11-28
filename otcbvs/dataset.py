from pathlib import Path

import numpy as np
from PIL import Image

from .export import read_annotations, write_annotations
from .model import MODALITIES, FrameFiles, FrameKey, ImageArray, Modality, Sample

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def load_image(path: Path, modality: Modality) -> ImageArray:
    with Image.open(path) as image:
        if modality == "ir" and image.mode in {"I", "F", "I;16", "I;16B", "I;16L"}:
            raise ValueError(f"{path}: ожидается 8-битный ИК-кадр")
        if modality == "ir":
            return np.array(image.convert("L"))
        return np.array(image if image.mode == "L" else image.convert("RGB"))


def write_image(path: Path, array: ImageArray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG")


def check_classes(classes: tuple[str, ...]) -> tuple[str, ...]:
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("classes.txt должен содержать непустой список уникальных классов")
    if any(not name or name.strip() != name or any(char in name for char in "\t\r\n") for name in classes):
        raise ValueError("Недопустимое имя класса")
    return classes


def write_classes(root: Path, classes: tuple[str, ...]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("".join(f"{name}\n" for name in check_classes(classes)), encoding="utf-8", newline="\n")


def annotation_path(root: Path, key: FrameKey, modality: Modality) -> Path:
    return root / key.sequence / "annotations" / modality / f"{key.frame}.txt"


def image_index(directory: Path) -> dict[str, Path]:
    found = {}
    if directory.is_dir():
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                if path.stem in found:
                    raise ValueError(f"В каталоге {directory} несколько изображений кадра {path.stem}")
                found[path.stem] = path
    return found


class Dataset:
    def __init__(self, root: Path):
        self.root = root.resolve()
        classes_path = self.root / "classes.txt"
        if not classes_path.is_file():
            raise ValueError(f"Файл классов не найден: {classes_path}")
        self.classes = check_classes(tuple(classes_path.read_text(encoding="utf-8-sig").splitlines()))
        self.frames = self._scan()

    def _scan(self) -> dict[str, FrameFiles]:
        frames = {}
        for sequence in sorted(self.root.iterdir()):
            if not sequence.is_dir() or not (sequence / "images").is_dir():
                continue
            images = {modality: image_index(sequence / "images" / modality) for modality in MODALITIES}
            if images["rgb"].keys() - images["ir"].keys():
                raise ValueError(f"{sequence.name}: найдены RGB-кадры без соответствующего ИК")
            for name in images["ir"]:
                key = FrameKey(sequence.name, name)
                paths = {modality: index[name] for modality, index in images.items() if name in index}
                annotations = {modality: annotation_path(self.root, key, modality) for modality in paths}
                frames[key.pair_id] = FrameFiles(key, paths, annotations)
        if not frames:
            raise ValueError(f"{self.root}: не найдено ни одного ИК-кадра в <последовательность>/images/ir")
        return frames

    def load(self, pair_id: str) -> Sample:
        if pair_id not in self.frames:
            raise ValueError(f"Кадр не найден: {pair_id}")
        files = self.frames[pair_id]
        images = {modality: load_image(path, modality) for modality, path in files.images.items()}
        annotations = {modality: read_annotations(path, files.key, modality) for modality, path in files.annotations.items()}
        sample = Sample(files.key, images, annotations)
        sample.validate(self.classes)
        return sample


def save_sample(root: Path, sample: Sample, classes: tuple[str, ...]) -> float:
    return save_frame(root / sample.key.sequence, sample, classes)


def save_frame(directory: Path, sample: Sample, classes: tuple[str, ...]) -> float:
    sample.validate(classes)
    error = 0.0
    for modality, array in sample.images.items():
        write_image(directory / "images" / modality / f"{sample.key.frame}.png", array)
        items = sample.annotations[modality]
        if items is not None:
            path = directory / "annotations" / modality / f"{sample.key.frame}.txt"
            error = max(error, write_annotations(path, sample.key, modality, items))
    return error
