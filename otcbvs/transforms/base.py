from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

import numpy as np

from ..model import ImageArray, Modality, Sample

Value = int | float | str


@dataclass(frozen=True)
class Parameter:
    name: str
    label: str
    default: Value
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[Value, ...] = ()

    def read(self, value: Value) -> Value:
        if isinstance(self.default, int):
            number = float(value)
            if not isfinite(number) or not number.is_integer():
                raise ValueError(f"{self.label}: ожидается целое число")
            result = int(number)
        elif isinstance(self.default, float):
            result = float(value)
        else:
            result = str(value)
        if self.choices and result not in self.choices:
            raise ValueError(f"{self.label}: допустимые значения {self.choices}")
        if isinstance(result, (int, float)):
            if not isfinite(result) or (self.minimum is not None and result < self.minimum) or (self.maximum is not None and result > self.maximum):
                raise ValueError(f"{self.label}: допустимый диапазон {self.minimum}–{self.maximum}")
        return result

    def describe(self) -> dict:
        return {"name": self.name, "label": self.label, "default": self.default, "minimum": self.minimum, "maximum": self.maximum, "choices": self.choices}


@dataclass(frozen=True)
class Context:
    references: tuple[ImageArray, ...] = ()
    donor: Sample | None = None
    min_visibility: float = 0.3
    min_area: float = 1.0


@dataclass(frozen=True)
class Outcome:
    sample: Sample
    affected: tuple[Modality, ...] = ()
    considered: int = 0
    dropped: int = 0
    note: str = ""


class Transform:
    name: ClassVar[str]
    label: ClassVar[str]
    probability: ClassVar[float] = 1.0
    modalities: ClassVar[tuple[Modality, ...]] = ("ir", "rgb")
    box_effect: ClassVar[str] = "Без изменения"
    parameters: ClassVar[tuple[Parameter, ...]] = ()

    def describe(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "class_name": type(self).__name__,
            "probability": self.probability,
            "modalities": self.modalities,
            "box_effect": self.box_effect,
            "deterministic_with_fixed_seed": True,
            "parameters": [parameter.describe() for parameter in self.parameters],
        }

    def settings(self, overrides: dict[str, Value]) -> dict[str, Value]:
        unexpected = set(overrides) - {parameter.name for parameter in self.parameters}
        if unexpected:
            raise ValueError(f"{self.name}: неизвестные параметры {', '.join(sorted(unexpected))}")
        return {parameter.name: parameter.read(overrides.get(parameter.name, parameter.default)) for parameter in self.parameters}

    def apply(self, sample: Sample, settings: dict[str, Value], rng: np.random.Generator, context: Context) -> Outcome:
        raise NotImplementedError


class ImageTransform(Transform):
    def apply(self, sample: Sample, settings: dict[str, Value], rng: np.random.Generator, context: Context) -> Outcome:
        images = dict(sample.images)
        affected = []
        for modality in self.modalities:
            if modality in images:
                local_rng = np.random.default_rng(rng.integers(0, 2**63))
                modified = self.process(images[modality], modality, settings, local_rng, context)
                if modified is not None:
                    images[modality] = modified
                    affected.append(modality)
        note = "" if affected else "Нет подходящей модальности или эталона"
        return Outcome(Sample(sample.key, images, sample.annotations), tuple(affected), note=note)

    def process(self, image: ImageArray, modality: Modality, settings: dict[str, Value], rng: np.random.Generator, context: Context) -> ImageArray | None:
        raise NotImplementedError
