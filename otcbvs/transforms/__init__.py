from .color import Binarization, ChromaRestoration, Equalization, Grayscale, StatisticalColorTransfer, YIQAdjustment
from .geometry import CropResize, Geometry, HorizontalFlip, Rotation, Scaling, Shear, Translation, VerticalFlip
from .noise import AnisotropicDiffusion, ExponentialNoise, GaussianFilter, GaussianNoise, MeanFilter, MedianFilter, RayleighNoise
from .patches import PatchBlend
from .thermal import GradientSharpen, ThermalContrast

TRANSFORMS = (
    GaussianNoise(),
    RayleighNoise(),
    ExponentialNoise(),
    MeanFilter(),
    GaussianFilter(),
    MedianFilter(),
    Equalization(),
    StatisticalColorTransfer(),
    YIQAdjustment(),
    Grayscale(),
    Binarization(),
    ChromaRestoration(),
    GradientSharpen(),
    PatchBlend(),
    Rotation(),
    Scaling(),
    Translation(),
    HorizontalFlip(),
    VerticalFlip(),
    Shear(),
    CropResize(),
    AnisotropicDiffusion(),
    ThermalContrast(),
)
BY_NAME = {transform.name: transform for transform in TRANSFORMS}
GEOMETRY = tuple(transform for transform in TRANSFORMS if isinstance(transform, Geometry))
