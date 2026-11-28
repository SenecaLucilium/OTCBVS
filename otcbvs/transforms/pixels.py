import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

RGB_TO_YIQ = np.array([[0.299, 0.587, 0.114], [0.595716, -0.274453, -0.321263], [0.211456, -0.522591, 0.311135]])
YIQ_TO_RGB = np.linalg.inv(RGB_TO_YIQ)


def byte(image: np.ndarray) -> np.ndarray:
    return np.rint(image).clip(0, 255).astype(np.uint8)


def luma(image: np.ndarray) -> np.ndarray:
    return image @ RGB_TO_YIQ[0] if image.ndim == 3 else image.astype(float)


def to_yiq(image: np.ndarray) -> np.ndarray:
    return image @ RGB_TO_YIQ.T


def from_yiq(image: np.ndarray) -> np.ndarray:
    return byte(image @ YIQ_TO_RGB.T)


def neighborhood(image: np.ndarray, size: int) -> np.ndarray:
    radius = size // 2
    padding = [(radius, radius), (radius, radius)] + [(0, 0)] * (image.ndim - 2)
    return sliding_window_view(np.pad(image, padding, mode="edge"), (size, size), axis=(0, 1))


def box_filter(image: np.ndarray, size: int) -> np.ndarray:
    return neighborhood(image, size).mean(axis=(-2, -1))


def gaussian(image: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3 * sigma)))
    coordinates = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (coordinates / sigma) ** 2)
    weights /= weights.sum()
    result = image.astype(float)
    for axis in (0, 1):
        padding = [(0, 0)] * image.ndim
        padding[axis] = (radius, radius)
        windows = sliding_window_view(np.pad(result, padding, mode="edge"), weights.size, axis=axis)
        result = (windows * weights).sum(axis=-1)
    return result


def gradients(gray: np.ndarray, middle: int) -> tuple[np.ndarray, np.ndarray]:
    kernel = np.array([[-1, 0, 1], [-middle, 0, middle], [-1, 0, 1]], dtype=float)
    windows = neighborhood(gray.astype(float), 3)
    return (windows * kernel).sum(axis=(-2, -1)), (windows * kernel.T).sum(axis=(-2, -1))


def histogram_equalization(gray: np.ndarray) -> np.ndarray:
    pixels = byte(gray)
    counts = np.bincount(pixels.ravel(), minlength=256)
    cumulative = counts.cumsum()
    first = cumulative[np.flatnonzero(counts)[0]]
    if first == pixels.size:
        return pixels
    lookup = byte((cumulative - first) * 255 / (pixels.size - first))
    return lookup[pixels]
