from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .batch import output_directory
from .dataset import save_sample, write_classes
from .model import Annotation, Box, FrameKey, Sample

CLASSES = ("person", "vehicle")
WIDTH = 192
HEIGHT = 128


def background(scene: int, rng: np.random.Generator) -> tuple[Image.Image, Image.Image]:
    yy, xx = np.indices((HEIGHT, WIDTH))
    texture = rng.normal(0, 2.5, (HEIGHT, WIDTH))
    level = 50 + scene * 5 + yy * 0.15 + 2 * np.sin(xx / 13) + texture
    ir = Image.fromarray(np.rint(level).clip(0, 255).astype(np.uint8))
    rgb = Image.fromarray(np.stack([channel.clip(0, 255).astype(np.uint8) for channel in (level + 6, level + 21, level + 26)], axis=-1))
    for image, road, sidewalk, stripe in ((ir, 72, 91, 104), (rgb, (62, 67, 74), (105, 102, 93), (142, 137, 113))):
        draw = ImageDraw.Draw(image)
        draw.polygon([(0, 79), (WIDTH, 56 + 4 * scene), (WIDTH, HEIGHT), (0, HEIGHT)], fill=road)
        draw.line([(0, 79), (WIDTH, 56 + 4 * scene)], fill=sidewalk, width=4)
        for left in range(-12, WIDTH, 38):
            draw.line([(left, 103 - left // 13), (left + 17, 102 - left // 13)], fill=stripe, width=2)
    return ir, rgb


def person(draw, x: int, y: int, scale: int, colors):
    head, body, pants = colors
    draw.ellipse((x + scale, y, x + 3 * scale - 1, y + 2 * scale - 1), fill=head)
    draw.rounded_rectangle((x, y + 2 * scale, x + 4 * scale - 1, y + 5 * scale), radius=scale // 2, fill=body)
    draw.line((x + scale, y + 4 * scale, x + scale, y + 7 * scale - 1), fill=pants, width=scale)
    draw.line((x + 2 * scale, y + 4 * scale, x + 3 * scale, y + 7 * scale - 1), fill=pants, width=scale)


def vehicle(draw, x: int, y: int, width: int, height: int, colors):
    shell, glass, wheels = colors
    draw.rounded_rectangle((x, y + height // 4, x + width - 1, y + height - 4), radius=4, fill=shell)
    draw.polygon([(x + width // 5, y + height // 3), (x + width // 3, y), (x + width * 3 // 4, y), (x + width * 4 // 5, y + height // 3)], fill=glass)
    for offset in (width // 6, width * 3 // 4):
        draw.ellipse((x + offset, y + height - 9, x + offset + 7, y + height - 1), fill=wheels)


def make_sample(scene: int, index: int, rng: np.random.Generator) -> Sample:
    key = FrameKey(f"scene_{scene + 1:02d}", f"{index + 1:04d}")
    ir, rgb = background(scene, rng)
    objects = []
    if index != 7:
        scale = 3 + (scene + index) % 3
        x, y = 17 + 13 * index + 4 * scene, 43 + (index % 3) * 4
        person(ImageDraw.Draw(ir), x, y, scale, (232, 193, 155))
        person(ImageDraw.Draw(rgb), x, y, scale, ((214, 169, 125), (54 + scene * 20, 132, 175), (42, 49, 67)))
        objects.append(("person", Box(x, y, x + 4 * scale, y + 7 * scale), "p1"))
        if (index + scene) % 3 != 1:
            width, height = 42 + 4 * (scene % 3), 24
            x, y = 135 - index * 13 + scene * 3, 87 + index % 4
            vehicle(ImageDraw.Draw(ir), x, y, width, height, (160 + scene * 10, 116, 208))
            vehicle(ImageDraw.Draw(rgb), x, y, width, height, ((175, 90 + scene * 14, 54), (88, 126, 154), (34, 39, 41)))
            objects.append(("vehicle", Box(x, y, x + width, y + height), "v1"))
    images = {"ir": np.array(ir)}
    if scene != 3:
        images["rgb"] = np.array(rgb)
    annotations = {modality: tuple(Annotation(key.pair_id, modality, label, box, track_id=track) for label, box, track in objects) for modality in images}
    if scene == 2 and index == 6:
        annotations["rgb"] = None
    return Sample(key, images, annotations)


def create_demo(destination: Path) -> dict:
    rng = np.random.default_rng(17)
    with output_directory(destination) as staging:
        write_classes(staging, CLASSES)
        for scene in range(4):
            for index in range(8):
                save_sample(staging, make_sample(scene, index, rng), CLASSES)
    return {"frames": 32, "paired_frames": 24, "sequences": 4, "classes": CLASSES}
