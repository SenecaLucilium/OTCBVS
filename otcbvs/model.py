from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Modality = Literal["ir", "rgb"]
MODALITIES = ("ir", "rgb")
ImageArray = NDArray[np.uint8]


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def coordinates(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def intersection(self, other: "Box") -> "Box":
        return Box(max(self.x1, other.x1), max(self.y1, other.y1), min(self.x2, other.x2), min(self.y2, other.y2))

    def iou(self, other: "Box") -> float:
        shared = self.intersection(other).area
        union = self.area + other.area - shared
        return shared / union if union > 0 else 0.0

    def validate(self, width: int, height: int) -> None:
        if not all(map(isfinite, self.coordinates)):
            raise ValueError("Координаты рамки должны быть конечными числами")
        if not (0 <= self.x1 < self.x2 <= width and 0 <= self.y1 < self.y2 <= height):
            raise ValueError(f"Рамка {self.coordinates} выходит за кадр {width}×{height} или имеет нулевую площадь")


@dataclass(frozen=True)
class Annotation:
    pair_id: str
    modality: Modality
    label: str
    box: Box
    occluded: bool = False
    truncated: bool = False
    track_id: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class FrameKey:
    sequence: str
    frame: str

    def __post_init__(self) -> None:
        for part in (self.sequence, self.frame):
            if not part or part in {".", ".."} or any(char in part for char in "/\\:\t\r\n\x00"):
                raise ValueError(f"Недопустимое имя последовательности или кадра: {part!r}")

    @property
    def pair_id(self) -> str:
        return f"{self.sequence}/{self.frame}"

    @classmethod
    def parse(cls, pair_id: str) -> "FrameKey":
        sequence, separator, frame = pair_id.partition("/")
        if not separator:
            raise ValueError("Укажите идентификатор вида последовательность/кадр")
        return cls(sequence, frame)


@dataclass
class Sample:
    key: FrameKey
    images: dict[Modality, ImageArray]
    annotations: dict[Modality, tuple[Annotation, ...] | None]

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.images["ir"].shape
        return width, height

    def validate(self, classes: tuple[str, ...]) -> None:
        if "ir" not in self.images or self.images.keys() - set(MODALITIES) or self.annotations.keys() != self.images.keys():
            raise ValueError("Кадр должен содержать ИК-изображение и состояние разметки для каждой модальности")
        ir = self.images["ir"]
        if ir.dtype != np.uint8 or ir.ndim != 2 or ir.size == 0:
            raise ValueError("ИК-кадр должен быть непустым 8-битным изображением")
        if "rgb" in self.images:
            rgb = self.images["rgb"]
            if rgb.dtype != np.uint8 or rgb.shape not in (ir.shape, (*ir.shape, 3)):
                raise ValueError("Цветной кадр должен иметь тот же размер, что и ИК-кадр")
        for modality, annotations in self.annotations.items():
            for item in annotations or ():
                if item.modality != modality or item.pair_id != self.key.pair_id or item.label not in classes:
                    raise ValueError(f"Разметка не соответствует кадру, модальности или перечню классов: {item}")
                if item.confidence is not None and not (0 <= item.confidence <= 1):
                    raise ValueError("Уверенность должна быть в диапазоне [0, 1]")
                item.box.validate(*self.size)


@dataclass(frozen=True)
class FrameFiles:
    key: FrameKey
    images: dict[Modality, Path]
    annotations: dict[Modality, Path]
