import json
from pathlib import Path

from .model import Annotation, Box, FrameKey, Modality

COORDINATE_TOLERANCE = 1e-3
EXTENSION_FIELDS = {"pair_id", "modality", "occluded", "truncated", "track_id", "confidence"}


def encode_annotations(items: tuple[Annotation, ...]) -> str:
    lines = []
    for item in items:
        coordinates = [format(value, ".12g") for value in item.box.coordinates]
        metadata = {
            "pair_id": item.pair_id,
            "modality": item.modality,
            "occluded": item.occluded,
            "truncated": item.truncated,
            "track_id": item.track_id,
            "confidence": item.confidence,
        }
        lines.append("\t".join([item.label, *coordinates, json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))]))
    return "".join(f"{line}\n" for line in lines)


def decode_annotations(text: str, key: FrameKey, modality: Modality) -> tuple[Annotation, ...]:
    items = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            fields = line.split("\t")
            if len(fields) not in (5, 6) or not fields[0]:
                raise ValueError("ожидаются класс, четыре координаты и необязательное расширение JSON")
            label, x1, y1, x2, y2 = fields[:5]
            metadata = json.loads(fields[5]) if len(fields) == 6 else {}
            if not isinstance(metadata, dict) or set(metadata) - EXTENSION_FIELDS:
                raise ValueError("неизвестные поля расширения")
            if metadata.get("pair_id", key.pair_id) != key.pair_id or metadata.get("modality", modality) != modality:
                raise ValueError("идентификатор пары или модальность не совпадает с путём")
            occluded = metadata.get("occluded", False)
            truncated = metadata.get("truncated", False)
            track = metadata.get("track_id")
            confidence = metadata.get("confidence")
            if type(occluded) is not bool or type(truncated) is not bool:
                raise ValueError("occluded и truncated должны быть логическими значениями")
            if track is not None and not isinstance(track, str):
                raise ValueError("track_id должен быть строкой")
            if confidence is not None and (type(confidence) not in (int, float) or not 0 <= confidence <= 1):
                raise ValueError("confidence должен быть числом от 0 до 1")
            box = Box(float(x1), float(y1), float(x2), float(y2))
            items.append(Annotation(key.pair_id, modality, label, box, occluded, truncated, track, confidence))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Строка {number}: {error}") from error
    return tuple(items)


def read_annotations(path: Path, key: FrameKey, modality: Modality) -> tuple[Annotation, ...] | None:
    if not path.exists():
        return None
    try:
        return decode_annotations(path.read_text(encoding="utf-8-sig"), key, modality)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def verify_roundtrip(original: tuple[Annotation, ...], restored: tuple[Annotation, ...] | None) -> float:
    if restored is None or len(original) != len(restored):
        raise ValueError("При обратном импорте изменилось число рамок")
    maximum = 0.0
    for before, after in zip(original, restored):
        if (before.pair_id, before.modality, before.label, before.occluded, before.truncated, before.track_id, before.confidence) != (after.pair_id, after.modality, after.label, after.occluded, after.truncated, after.track_id, after.confidence):
            raise ValueError("При обратном импорте изменились атрибуты рамки")
        maximum = max(maximum, *(abs(a - b) for a, b in zip(before.box.coordinates, after.box.coordinates)))
    if maximum > COORDINATE_TOLERANCE:
        raise ValueError(f"Погрешность координат {maximum:g} px превышает {COORDINATE_TOLERANCE:g} px")
    return maximum


def write_annotations(path: Path, key: FrameKey, modality: Modality, items: tuple[Annotation, ...]) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encode_annotations(items), encoding="utf-8", newline="\n")
    return verify_roundtrip(items, read_annotations(path, key, modality))
