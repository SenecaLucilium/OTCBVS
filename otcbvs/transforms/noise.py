import numpy as np

from .base import ImageTransform, Parameter
from .pixels import box_filter, byte, gaussian, neighborhood


class GaussianNoise(ImageTransform):
    name = "gaussian_noise"
    label = "Шум Гаусса"
    probability = 0.3
    parameters = (Parameter("sigma_rgb", "σ RGB, DN", 6.0, 3, 12), Parameter("sigma_ir", "σ ИК, %", 2.0, 1, 5))

    def process(self, image, modality, settings, rng, context):
        sigma = settings["sigma_rgb"] if modality == "rgb" else 255 * settings["sigma_ir"] / 100
        return byte(image + rng.normal(0, sigma, image.shape))


class RayleighNoise(ImageTransform):
    name = "rayleigh_noise"
    label = "Шум Рэлея"
    modalities = ("ir",)
    probability = 0.15
    parameters = (Parameter("scale", "Масштаб, DN", 5.0, 2, 12),)

    def process(self, image, modality, settings, rng, context):
        return byte(image + rng.rayleigh(settings["scale"], image.shape))


class ExponentialNoise(ImageTransform):
    name = "exponential_noise"
    label = "Экспоненциальный шум"
    modalities = ("ir",)
    probability = 0.15
    parameters = (Parameter("scale", "Масштаб, DN", 7.0, 3, 16),)

    def process(self, image, modality, settings, rng, context):
        return byte(image + rng.exponential(settings["scale"], image.shape))


class MeanFilter(ImageTransform):
    name = "mean_filter"
    label = "Усредняющий фильтр"
    probability = 0.15
    parameters = (Parameter("size", "Размер окна", 3, choices=(3, 5)),)

    def process(self, image, modality, settings, rng, context):
        return byte(box_filter(image, settings["size"]))


class GaussianFilter(ImageTransform):
    name = "gaussian_filter"
    label = "Фильтр Гаусса"
    probability = 0.2
    parameters = (Parameter("sigma", "σ, px", 0.9, 0.5, 2.0),)

    def process(self, image, modality, settings, rng, context):
        return byte(gaussian(image, settings["sigma"]))


class MedianFilter(ImageTransform):
    name = "median_filter"
    label = "Медианный фильтр 3×3"
    probability = 0.15

    def process(self, image, modality, settings, rng, context):
        return byte(np.median(neighborhood(image, 3), axis=(-2, -1)))


class AnisotropicDiffusion(ImageTransform):
    name = "anisotropic_diffusion"
    label = "Анизотропная диффузия"
    probability = 0.15
    parameters = (Parameter("iterations", "Итерации", 12, 8, 20), Parameter("kappa", "κ, DN", 35.0, 20, 60))

    def process(self, image, modality, settings, rng, context):
        result = image.astype(float)
        kappa = settings["kappa"]
        padding = [(1, 1), (1, 1)] + [(0, 0)] * (result.ndim - 2)
        for _ in range(settings["iterations"]):
            padded = np.pad(result, padding, mode="edge")
            neighbors = (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:])
            differences = np.stack([neighbor - result for neighbor in neighbors])
            result += 0.2 * (differences * np.exp(-(differences / kappa) ** 2)).sum(axis=0)
        return byte(result)
