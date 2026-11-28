import unittest
from collections import Counter
from pathlib import Path

from otcbvs.dataset import Dataset

OSU_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "osu01"
OSU_FRAME_COUNTS = (31, 28, 23, 18, 23, 18, 22, 24, 73, 24)


class OsuDatasetChecks(unittest.TestCase):
    def test_all_original_sequences_load_with_pedestrian_annotations(self):
        if not OSU_DIRECTORY.is_dir():
            self.skipTest("OSU Dataset 01 отсутствует в рабочей копии")
        dataset = Dataset(OSU_DIRECTORY)
        sample_files = next(iter(dataset.frames.values()))
        lfs_prefix = b"version https://git-lfs.github.com/spec/v1"
        with sample_files.images["ir"].open("rb") as image:
            if image.read(len(lfs_prefix)) == lfs_prefix:
                self.skipTest("Изображения OSU не загружены: выполните git lfs pull")

        self.assertEqual(dataset.classes, ("person",))
        frame_counts = Counter(frame.key.sequence for frame in dataset.frames.values())
        expected = {f"{index:05}": count for index, count in enumerate(OSU_FRAME_COUNTS, 1)}
        self.assertEqual(frame_counts, expected)
        box_count = 0
        for pair_id in dataset.frames:
            with self.subTest(pair_id=pair_id):
                sample = dataset.load(pair_id)
                self.assertEqual(sample.size, (360, 240))
                self.assertEqual(set(sample.images), {"ir"})
                annotations = sample.annotations["ir"]
                self.assertTrue(annotations)
                box_count += len(annotations)
        self.assertEqual(box_count, 984)
