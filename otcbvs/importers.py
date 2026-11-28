import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .batch import output_directory
from .dataset import IMAGE_SUFFIXES, load_image, save_sample, write_classes
from .model import Annotation, Box, FrameKey, Sample

NATIVE_BOX = re.compile(r"\(\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*\)")
NATIVE_FRAME = re.compile(r"^(\S+\.(?:bmp|png|jpe?g|tiff?))\s*(\d+)\s*(.*)$", re.IGNORECASE)
FRAME_NUMBER = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class SourceObject:
    box: Box
    label: str
    track_id: str | None = None
    occluded: bool = False
    truncated: bool = False
    confidence: float | None = None


def native_frames(path: Path, coordinates: str) -> dict[str, tuple[SourceObject, ...]]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip() and not line.lstrip().startswith("%")]
    if not lines:
        raise ValueError(f"Пустой файл разметки: {path}")
    declared = int(lines[0])
    results = {}
    for row, line in enumerate(lines[1:], 2):
        match = NATIVE_FRAME.fullmatch(line)
        if not match:
            raise ValueError(f"{path}: запись кадра {row} не соответствует формату OSU Dataset 01")
        filename, count, body = match.groups()
        found = list(NATIVE_BOX.finditer(body))
        if int(count) != len(found) or NATIVE_BOX.sub("", body).strip():
            raise ValueError(f"{path}: неверное число рамок для {filename}")
        if filename in results or Path(filename).name != filename or "\\" in filename:
            raise ValueError(f"{path}: недопустимое или повторное имя {filename}")
        objects = []
        for entry in found:
            x1, y1, x2, y2 = map(int, entry.groups())
            if coordinates == "matlab":
                x1, y1 = x1 - 1, y1 - 1
            elif coordinates == "zero-inclusive":
                x2, y2 = x2 + 1, y2 + 1
            objects.append(SourceObject(Box(x1, y1, x2, y2), "person"))
        results[filename] = tuple(objects)
    if declared != len(results):
        raise ValueError(f"{path}: заявлено {declared} кадров, прочитано {len(results)}")
    return results


def text_flag(node, name: str) -> bool:
    value = node.get(name)
    if value is None:
        return False
    if value.lower() not in {"0", "1", "false", "true", "no", "yes"}:
        raise ValueError(f"Неверное значение CVML {name}: {value}")
    return value.lower() in {"1", "true", "yes"}


def cvml_frames(path: Path, label: str, offset: int) -> dict[int, tuple[SourceObject, ...]]:
    root = ET.parse(path).getroot()
    result = {}
    for frame in root.iter("frame"):
        index = int(frame.attrib["number"]) + offset
        if index in result:
            raise ValueError(f"Повторный номер CVML: {index}")
        if frame.find("objectlist") is None:
            continue
        items = []
        for node in frame.findall("./objectlist/object"):
            box = node.find("box")
            if box is None:
                raise ValueError(f"В CVML нет рамки объекта {node.get('id')} в кадре {index}")
            width, height = float(box.attrib["w"]), float(box.attrib["h"])
            if "xc" in box.attrib and "yc" in box.attrib:
                left = float(box.attrib["xc"]) - width / 2
                top = float(box.attrib["yc"]) - height / 2
            else:
                left, top = float(box.attrib["x"]), float(box.attrib["y"])
            confidence = node.get("confidence")
            items.append(SourceObject(Box(left, top, left + width, top + height), label, node.get("id"), text_flag(node, "occluded"), text_flag(node, "truncated"), float(confidence) if confidence is not None else None))
        result[index] = tuple(items)
    if not result:
        raise ValueError(f"В CVML не найдено кадров с разметкой: {path}")
    return result


def clipped_annotations(key, modality, objects, width, height):
    if objects is None:
        return None
    frame = Box(0, 0, width, height)
    items = []
    for obj in objects:
        if not all(map(isfinite, obj.box.coordinates)) or obj.box.area <= 0:
            raise ValueError(f"{key.pair_id}: некорректная исходная рамка {obj.box}")
        box = obj.box.intersection(frame)
        if box.area <= 0:
            raise ValueError(f"{key.pair_id}: исходная рамка находится вне кадра")
        items.append(Annotation(key.pair_id, modality, obj.label, box, obj.occluded, obj.truncated or box != obj.box, obj.track_id, obj.confidence))
    return tuple(items)


def add_frame(staging, key, paths, objects, classes):
    images = {modality: load_image(path, modality) for modality, path in paths.items()}
    height, width = images["ir"].shape
    annotations = {modality: clipped_annotations(key, modality, objects, width, height) for modality in images}
    save_sample(staging, Sample(key, images, annotations), classes)


def import_osu01(source: Path, destination: Path, coordinates: str) -> dict:
    if not source.is_dir():
        raise ValueError(f"Папка не найдена: {source}")
    native = sorted(path for path in source.rglob("groundTruth.txt") if path.is_file())
    if not native:
        raise ValueError(f"Файлы groundTruth.txt не найдены в {source}")
    classes = ("person",)
    handled, sequences = 0, set()
    with output_directory(destination) as staging:
        write_classes(staging, classes)
        for annotation in native:
            sequence = annotation.parent.name
            if sequence in sequences:
                raise ValueError(f"Повторное имя последовательности: {sequence}")
            sequences.add(sequence)
            for filename, objects in native_frames(annotation, coordinates).items():
                path = annotation.parent / filename
                if not path.is_file():
                    raise ValueError(f"В OSU Dataset 01 отсутствует кадр {path}")
                key = FrameKey(sequence, path.stem)
                add_frame(staging, key, {"ir": path}, objects, classes)
                handled += 1
        if not handled:
            raise ValueError("В исходном датасете нет кадров")
    return {"frames": handled, "sequences": sorted(sequences), "classes": classes}


def indexed_images(root: Path) -> dict[int, Path]:
    if not root.is_dir():
        raise ValueError(f"Папка не найдена: {root}")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and "__MACOSX" not in path.parts and not path.name.startswith("."):
            number = FRAME_NUMBER.search(path.stem)
            if number is None:
                raise ValueError(f"Имя кадра должно заканчиваться номером: {path.name}")
            index = int(number.group())
            if index in result:
                raise ValueError(f"В {root} повторяется номер кадра {index}")
            result[index] = path
    if not result:
        raise ValueError(f"Кадры не найдены в {root}")
    return result


def import_sequence(destination: Path, sequence: str, ir_directory: Path, rgb_directory: Path | None, cvml: Path | None, offset: int, label: str, append: bool = False) -> dict:
    FrameKey(sequence, "0")
    if label not in {"person", "vehicle"}:
        raise ValueError("Поддерживаются классы person и vehicle")
    infrared = indexed_images(ir_directory)
    visible = indexed_images(rgb_directory) if rgb_directory is not None else {}
    if visible.keys() - infrared.keys():
        raise ValueError("Есть RGB-кадры без соответствующего ИК-кадра")
    tracked = cvml_frames(cvml, label, offset) if cvml is not None else {}
    if tracked.keys() - infrared.keys():
        raise ValueError("В CVML есть неизвестные номера кадров. Проверьте последовательность и --frame-offset")
    classes = ("person", "vehicle")
    target = destination / sequence if append else destination
    if append:
        class_file = destination / "classes.txt"
        if not class_file.is_file() or tuple(class_file.read_text(encoding="utf-8-sig").splitlines()) != classes:
            raise ValueError("Добавить последовательность можно в набор с классами person и vehicle в этом порядке")
    with output_directory(target) as staging:
        root = staging
        if append:
            root = staging / "tree"
        else:
            write_classes(root, classes)
        for index, path in infrared.items():
            key = FrameKey(sequence, f"{index:06d}")
            paths = {"ir": path, "rgb": visible[index]} if index in visible else {"ir": path}
            add_frame(root, key, paths, tracked.get(index), classes)
        if append:
            assembled = root / sequence
            for child in assembled.iterdir():
                child.rename(staging / child.name)
            assembled.rmdir()
            root.rmdir()
    return {"frames": len(infrared), "paired_frames": len(visible), "annotated_frames": len(tracked), "sequence": sequence, "classes": classes}
