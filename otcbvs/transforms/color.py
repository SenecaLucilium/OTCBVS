import numpy as np

from .base import ImageTransform, Parameter
from .pixels import box_filter, byte, from_yiq, histogram_equalization, luma, to_yiq


class Equalization(ImageTransform):
    name = "equalization"
    label = "Эквализация гистограммы"
    parameters = (Parameter("target", "Модальность", "ir", choices=("ir", "rgb", "both")),)

    def process(self, image, modality, settings, rng, context):
        if settings["target"] not in (modality, "both"):
            return None
        if image.ndim == 2:
            return histogram_equalization(image)
        yiq = to_yiq(image)
        yiq[..., 0] = histogram_equalization(yiq[..., 0])
        return from_yiq(yiq)


class StatisticalColorTransfer(ImageTransform):
    name = "color_transfer"
    label = "Статистическая цветокоррекция"
    probability = 0.2
    modalities = ("rgb",)

    def process(self, image, modality, settings, rng, context):
        if image.ndim != 3 or not context.references:
            return None
        source = image.reshape(-1, 3).astype(float)
        reference = np.concatenate([item.reshape(-1, 3) for item in context.references])
        source_mean = source.mean(axis=0)
        source_std = source.std(axis=0)
        reference_mean = reference.mean(axis=0)
        reference_std = reference.std(axis=0)
        gain = np.divide(reference_std, source_std, out=np.ones(3), where=source_std > 1e-8)
        return byte((image - source_mean) * gain + reference_mean)


class YIQAdjustment(ImageTransform):
    name = "yiq"
    label = "Преобразование YIQ"
    probability = 0.25
    modalities = ("rgb",)
    parameters = (Parameter("y_offset", "Сдвиг Y, DN", 12.0, -40, 40), Parameter("i_gain", "Масштаб I", 0.9, 0.5, 1.5), Parameter("q_gain", "Масштаб Q", 1.1, 0.5, 1.5))

    def process(self, image, modality, settings, rng, context):
        if image.ndim != 3:
            return None
        yiq = to_yiq(image)
        yiq[..., 0] += settings["y_offset"]
        yiq[..., 1] *= settings["i_gain"]
        yiq[..., 2] *= settings["q_gain"]
        return from_yiq(yiq)


class Grayscale(ImageTransform):
    name = "grayscale"
    label = "RGB → Gray"
    probability = 0.08
    modalities = ("rgb",)

    def process(self, image, modality, settings, rng, context):
        return byte(luma(image))


class Binarization(ImageTransform):
    name = "binarize"
    label = "RGB → Binary"
    probability = 0.06
    modalities = ("rgb",)
    parameters = (Parameter("weight", "Коэффициент контраста", 0.25, -1, 1),)

    def process(self, image, modality, settings, rng, context):
        gray = luma(image)
        threshold = np.clip(gray.mean() + settings["weight"] * gray.std(), 0.0, 255.0)
        return np.where(gray > threshold, 255, 0).astype(np.uint8)


def intensity_keys(gray: np.ndarray, size: int) -> np.ndarray:
    mean = box_filter(gray, size)
    deviation = np.sqrt(np.maximum(0, box_filter(gray ** 2, size) - mean ** 2))
    intensity = (gray.clip(0, 255) / 8).astype(int)
    level = (mean.clip(0, 255) / 32).astype(int)
    spread = (deviation.clip(0, 127) / 16).astype(int)
    return intensity * 64 + level * 8 + spread


def index_features(keys: np.ndarray) -> np.ndarray:
    return np.column_stack((keys // 64, keys // 8 % 8, keys % 8)) * np.array([2, 1, 1])


class ChromaRestoration(ImageTransform):
    name = "restore_chroma"
    label = "Восстановление цветности"
    probability = 0.1
    modalities = ("rgb",)
    parameters = (Parameter("window", "Окно окрестности", 7, choices=(3, 5, 7, 9, 11)),)

    def process(self, image, modality, settings, rng, context):
        if not context.references:
            return None
        size = settings["window"]
        counts = np.zeros(2048)
        totals = np.zeros((2048, 2))
        for reference in context.references[:3]:
            yiq = to_yiq(reference)
            keys = intensity_keys(yiq[..., 0], size).ravel()
            counts += np.bincount(keys, minlength=2048)
            for index in range(2):
                totals[:, index] += np.bincount(keys, weights=yiq[..., index + 1].ravel(), minlength=2048)
        present = np.flatnonzero(counts)
        palette = totals[present] / counts[present, None]
        gray = luma(image)
        keys = intensity_keys(gray, size)
        unique, indices = np.unique(keys, return_inverse=True)
        source = index_features(present)
        matched = []
        for start in range(0, len(unique), 128):
            target = index_features(unique[start:start + 128])
            distances = ((target[:, None, :] - source) ** 2).sum(axis=-1)
            matched.append(palette[distances.argmin(axis=1)])
        chroma = np.concatenate(matched)[indices].reshape(*gray.shape, 2)
        return from_yiq(np.dstack((gray, box_filter(chroma, 3))))
