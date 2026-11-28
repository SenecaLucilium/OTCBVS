from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import Dataset, load_image
from .model import FrameKey, Sample
from .transforms import BY_NAME, GEOMETRY, TRANSFORMS
from .transforms.base import Context, Value
from .transforms.geometry import Geometry


@dataclass(frozen=True)
class Step:
    name: str
    parameters: dict[str, Value] = field(default_factory=dict)
    probability: float | None = None

    def resolved(self) -> "Step":
        if self.name not in BY_NAME:
            raise ValueError(f"Неизвестный алгоритм: {self.name}")
        transform = BY_NAME[self.name]
        probability = float(self.probability) if self.probability is not None else transform.probability
        if not isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"{self.name}: вероятность должна быть в диапазоне [0, 1]")
        return Step(self.name, transform.settings(self.parameters), probability)


@dataclass(frozen=True)
class Plan:
    steps: tuple[Step, ...]
    min_visibility: float = 0.3
    min_area: float = 1.0
    limit_geometry: bool = False

    def resolved(self) -> "Plan":
        if not isfinite(self.min_visibility) or not 0 <= self.min_visibility <= 1:
            raise ValueError("Минимальная видимость должна быть в диапазоне [0, 1]")
        if not isfinite(self.min_area) or self.min_area <= 0:
            raise ValueError("Минимальная площадь должна быть положительной")
        steps = tuple(step.resolved() for step in self.steps)
        if self.limit_geometry and sum(step.probability for step in steps if isinstance(BY_NAME[step.name], Geometry)) > 1:
            raise ValueError("Сумма вероятностей ограниченной геометрии не должна превышать 1")
        return replace(self, steps=steps)

    @classmethod
    def from_dict(cls, data: dict) -> "Plan":
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            raise ValueError("План должен содержать список steps")
        unknown = data.keys() - {"steps", "min_visibility", "min_area", "limit_geometry"}
        if unknown:
            raise ValueError(f"Неизвестные поля плана: {', '.join(sorted(unknown))}")
        return cls(tuple(Step(**item) for item in data["steps"]), float(data.get("min_visibility", 0.3)), float(data.get("min_area", 1.0)), data.get("limit_geometry", False)).resolved()


def profile(name: str) -> Plan:
    if name == "none":
        return Plan(())
    if name == "geometry":
        return Plan(tuple(Step(transform.name) for transform in GEOMETRY), limit_geometry=True)
    if name == "full":
        return Plan(tuple(Step(transform.name) for transform in TRANSFORMS), limit_geometry=True)
    raise ValueError(f"Неизвестный профиль: {name}")


def checked_seed(seed: int) -> int:
    if not 0 <= seed < 2**64:
        raise ValueError("Seed должен быть целым числом от 0 до 2⁶⁴−1")
    return seed


def frame_seed(seed: int, frame: int, copy: int) -> int:
    sequence = np.random.SeedSequence([checked_seed(seed), frame, copy])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def rekey(sample: Sample, key: FrameKey) -> Sample:
    annotations = {modality: None if items is None else tuple(replace(item, pair_id=key.pair_id) for item in items) for modality, items in sample.annotations.items()}
    return Sample(key, sample.images, annotations)


@dataclass(frozen=True)
class Resources:
    reference_ids: tuple[str, ...] = ()
    donor_id: str | None = None


@dataclass(frozen=True)
class BatchInput:
    sample: Sample
    resources: Resources
    events: tuple[dict, ...]


class Augmenter:
    def __init__(self, dataset: Dataset, candidate_ids: tuple[str, ...] | None = None):
        self.dataset = dataset
        self.candidate_ids = tuple(dataset.frames) if candidate_ids is None else candidate_ids
        self._sizes: dict[Path, tuple[int, int]] = {}

    def _size(self, path: Path) -> tuple[int, int]:
        if path not in self._sizes:
            with Image.open(path) as image:
                self._sizes[path] = image.size
        return self._sizes[path]

    def _reference_ids(self, source: Sample, rng: np.random.Generator) -> tuple[str, ...]:
        if "rgb" not in source.images:
            return ()
        candidates = [pair_id for pair_id in self.candidate_ids if pair_id != source.key.pair_id and "rgb" in self.dataset.frames[pair_id].images]
        if not candidates:
            return (source.key.pair_id,)
        indices = rng.choice(len(candidates), size=min(3, len(candidates)), replace=False)
        return tuple(candidates[index] for index in indices)

    def _donor_id(self, source: Sample, rng: np.random.Generator) -> str | None:
        candidates = [pair_id for pair_id in self.candidate_ids if pair_id != source.key.pair_id and source.images.keys() <= self.dataset.frames[pair_id].images.keys()]
        for index in rng.permutation(len(candidates)):
            pair_id = candidates[index]
            files = self.dataset.frames[pair_id]
            if self._size(files.images["ir"]) == source.size and all(items is None or files.annotations[modality].is_file() for modality, items in source.annotations.items()):
                return pair_id
        return None

    def run(self, pair_id: str, plan: Plan, seed: int, explicit: Resources | None = None) -> BatchInput:
        root_rng = np.random.default_rng(checked_seed(seed))
        resource_rng = np.random.default_rng(root_rng.integers(0, 2**63))
        selected = self._select(plan, root_rng)
        sample = self.dataset.load(pair_id)
        names = {step.name for step, enabled in zip(plan.steps, selected) if enabled}
        if explicit is None:
            references = self._reference_ids(sample, resource_rng) if names & {"color_transfer", "restore_chroma"} else ()
            donor_id = self._donor_id(sample, resource_rng) if "patch_blend" in names else None
            resources = Resources(references, donor_id)
        else:
            resources = explicit
        if len(resources.reference_ids) > 3 or len(set(resources.reference_ids)) != len(resources.reference_ids):
            raise ValueError("Разрешено указать до трёх разных цветных эталонов")
        if resources.donor_id == pair_id:
            raise ValueError("Кадр-донор должен отличаться от исходного")
        references = []
        for ref_id in resources.reference_ids:
            frame = self.dataset.frames.get(ref_id)
            if frame is None or "rgb" not in frame.images:
                raise ValueError(f"У эталона {ref_id} нет RGB-кадра")
            image = load_image(frame.images["rgb"], "rgb")
            if image.ndim == 3:
                references.append(image)
        donor = self.dataset.load(resources.donor_id) if resources.donor_id is not None else None
        context = Context(tuple(references), donor, plan.min_visibility, plan.min_area)
        events = []
        for step, enabled in zip(plan.steps, selected):
            local_seed = int(root_rng.integers(0, 2**63))
            event = {"name": step.name, "parameters": step.parameters, "probability": step.probability, "seed": local_seed, "affected": [], "considered": 0, "dropped": 0}
            if enabled:
                result = BY_NAME[step.name].apply(sample, step.parameters, np.random.default_rng(local_seed), context)
                sample = result.sample
                sample.validate(self.dataset.classes)
                event.update(affected=list(result.affected), considered=result.considered, dropped=result.dropped, note=result.note)
            else:
                event["note"] = "Пропущено по плану"
            events.append(event)
        return BatchInput(sample, resources, tuple(events))

    @staticmethod
    def _select(plan: Plan, rng: np.random.Generator) -> list[bool]:
        draw = rng.random() if plan.limit_geometry else 0
        upper = 0.0
        selected = []
        for step in plan.steps:
            if plan.limit_geometry and isinstance(BY_NAME[step.name], Geometry):
                lower = upper
                upper += step.probability
                selected.append(lower <= draw < upper)
            else:
                selected.append(rng.random() < step.probability)
        return selected


def drop_statistics(events: list[dict] | tuple[dict, ...]) -> dict:
    considered = sum(event["considered"] for event in events)
    dropped = sum(event["dropped"] for event in events)
    return {"considered": considered, "dropped": dropped, "drop_fraction": dropped / considered if considered else 0.0}
