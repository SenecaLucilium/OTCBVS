import numpy as np

from .base import ImageTransform, Outcome, Parameter, Transform
from .pixels import byte, gaussian, gradients, luma
from ..model import Sample


class GradientSharpen(ImageTransform):
    name = "sharpen"
    label = "Собель / Превитт и нерезкое маскирование"
    probability = 0.2
    parameters = (Parameter("operator", "Оператор", "sobel", choices=("sobel", "prewitt")), Parameter("strength", "k", 0.5, 0.3, 0.9))

    def process(self, image, modality, settings, rng, context):
        middle = 2 if settings["operator"] == "sobel" else 1
        gx, gy = gradients(luma(image), middle)
        magnitude = np.hypot(gx, gy)
        edge_weight = np.minimum(1.0, magnitude / (255 * (middle + 2)))
        if image.ndim == 3:
            edge_weight = edge_weight[..., None]
        detail = image - gaussian(image, 1.1)
        return byte(image + settings["strength"] * (0.5 + 0.5 * edge_weight) * detail)


class ThermalContrast(Transform):
    name = "thermal_contrast"
    label = "Физическое моделирование ИК-контраста"
    probability = 0.35
    modalities = ("ir",)
    parameters = (Parameter("mode", "Эффект", "all", choices=("all", "signature", "haze", "overheat", "depth_blur")), Parameter("delta_t", "ΔT, K", 6.0, 2, 15), Parameter("dn_per_kelvin", "Чувствительность, DN/K", 3.0, 0.1, 15), Parameter("beta", "β", 0.6, 0.2, 2.0), Parameter("ambient", "Яркость атмосферы, DN", 110.0, 0, 255), Parameter("overheat", "Перегрев фона, DN", 15.0, 0, 80), Parameter("blur_sigma", "Размытие, px", 1.5, 0.5, 5))

    def apply(self, sample, settings, rng, context):
        image = sample.images["ir"].astype(float)
        height, width = image.shape
        mode = settings["mode"]
        boxes = sample.annotations["ir"] or ()
        if mode == "signature" and not boxes:
            return Outcome(sample, note="Имитировать тепловую подпись можно при наличии рамок")
        mask = np.zeros_like(image)
        x = np.arange(width)
        y = np.arange(height)
        for item in boxes:
            box = item.box
            x_coverage = np.maximum(0, np.minimum(x + 1, box.x2) - np.maximum(x, box.x1))
            y_coverage = np.maximum(0, np.minimum(y + 1, box.y2) - np.maximum(y, box.y1))
            mask = np.maximum(mask, y_coverage[:, None] * x_coverage[None, :])
        sigma = settings["blur_sigma"]
        if boxes:
            mask = gaussian(mask, sigma)
        depth = np.linspace(1.0, 0.0, height).reshape(-1, 1)
        if mode in ("all", "signature"):
            image += mask * settings["delta_t"] * settings["dn_per_kelvin"]
        if mode in ("all", "overheat"):
            image += settings["overheat"] * (1 - mask)
        if mode in ("all", "haze"):
            transmission = np.exp(-settings["beta"] * depth)
            image = transmission * image + (1 - transmission) * settings["ambient"]
        if mode in ("all", "depth_blur"):
            image = (1 - depth) * image + depth * gaussian(image, sigma)
        return Outcome(Sample(sample.key, {**sample.images, "ir": byte(image)}, sample.annotations), ("ir",))
