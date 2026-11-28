import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from otcbvs.batch import read_json, replay, run_batch
from otcbvs.dataset import Dataset, annotation_path, save_sample, write_classes
from otcbvs.demo import create_demo
from otcbvs.detector import Detection
from otcbvs.evaluation import evaluate
from otcbvs.importers import import_osu01, import_sequence
from otcbvs.metrics import calculate
from otcbvs.model import Annotation, Box, FrameKey, Sample
from otcbvs.pipeline import Augmenter, Plan, Resources, Step
from otcbvs.transforms import BY_NAME, TRANSFORMS
from otcbvs.transforms.base import Context


class ProjectChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def demo(self):
        path = self.root / "demo"
        create_demo(path)
        return Dataset(path)

    def test_export_preserves_flags_and_distinguishes_missing_from_empty(self):
        classes = ("person",)
        write_classes(self.root, classes)
        key = FrameKey("sequence", "0001")
        image = np.zeros((24, 32), dtype=np.uint8)
        item = Annotation(key.pair_id, "ir", "person", Box(1.125, 0, 11.75, 20), True, True, "track-3", 0.7)
        sample = Sample(key, {"ir": image, "rgb": np.dstack((image, image, image))}, {"ir": (item,), "rgb": ()})
        self.assertLessEqual(save_sample(self.root, sample, classes), 1e-3)
        dataset = Dataset(self.root)
        self.assertEqual(dataset.load(key.pair_id).annotations, sample.annotations)
        empty = annotation_path(self.root, key, "rgb")
        self.assertEqual(empty.read_bytes(), b"")
        empty.unlink()
        self.assertIsNone(dataset.load(key.pair_id).annotations["rgb"])

    def test_all_transforms_run_individually_with_fixed_seed(self):
        dataset = self.demo()
        augmenter = Augmenter(dataset)
        pair_id = "scene_01/0001"
        context = Resources(("scene_01/0002",), "scene_01/0003")
        source = dataset.load(pair_id)
        for transform in TRANSFORMS:
            with self.subTest(transform=transform.name):
                plan = Plan((Step(transform.name, probability=1),)).resolved()
                first = augmenter.run(pair_id, plan, 117, context)
                second = augmenter.run(pair_id, plan, 117, context)
                self.assertTrue(first.events[0]["affected"])
                self.assertEqual(first.sample.size, source.size)
                self.assertEqual(first.sample.annotations, second.sample.annotations)
                self.assertEqual(first.events, second.events)
                for modality in first.sample.images:
                    np.testing.assert_array_equal(first.sample.images[modality], second.sample.images[modality])

    def test_horizontal_reflection_and_clipping_are_shared_by_modalities(self):
        source = self.demo().load("scene_01/0001")
        width, height = source.size
        box = Box(0, 0, 10, height)
        images = {modality: pixels for modality, pixels in source.images.items()}
        annotations = {modality: (Annotation(source.key.pair_id, modality, "person", box),) for modality in images}
        sample = Sample(source.key, images, annotations)
        flip = BY_NAME["flip_horizontal"].apply(sample, {}, np.random.default_rng(2), Context())
        for modality, pixels in images.items():
            np.testing.assert_array_equal(flip.sample.images[modality], pixels[:, ::-1])
            self.assertEqual(flip.sample.annotations[modality][0].box, Box(width - 10, 0, width, height))
        translation = BY_NAME["translate"]
        settings = translation.settings({"x_fraction": -4 / width, "y_fraction": 0})
        partial = translation.apply(sample, settings, np.random.default_rng(2), Context())
        self.assertEqual(partial.sample.annotations["ir"][0].box, Box(0, 0, 6, height))
        self.assertTrue(partial.sample.annotations["ir"][0].truncated)
        strict = translation.apply(sample, settings, np.random.default_rng(2), Context(min_visibility=0.8))
        self.assertEqual((strict.considered, strict.dropped), (2, 2))

    def test_batch_replays_bytes_and_refuses_modified_input(self):
        dataset = self.demo()
        destination = self.root / "export"
        plan = Plan((Step("gaussian_noise", probability=1), Step("crop_resize", probability=1)))
        summary = run_batch(dataset, destination, plan, 44)
        self.assertEqual(summary["frames"], 32)
        manifest = destination / "manifest.json"
        record = read_json(manifest)["records"][0]
        recreated = self.root / "recreated"
        replay(dataset, manifest, record["output"], recreated)
        for path, digest in record["output_files"].items():
            if digest is not None:
                self.assertEqual((destination / path).read_bytes(), (recreated / path).read_bytes())
        image = next(iter(dataset.frames[record["source"]].images.values()))
        image.write_bytes(image.read_bytes() + b"modified")
        with self.assertRaisesRegex(ValueError, "не совпадают"):
            replay(dataset, manifest, record["output"], self.root / "bad")
        self.assertFalse((self.root / "bad").exists())

    def test_rejects_invalid_parameters_and_occupied_output(self):
        with self.assertRaisesRegex(ValueError, "диапазон"):
            Step("thermal_contrast", {"delta_t": 1}).resolved()
        with self.assertRaisesRegex(ValueError, "допустимые значения"):
            Step("mean_filter", {"size": 7}).resolved()
        dataset = self.demo()
        destination = self.root / "occupied"
        destination.mkdir()
        marker = destination / "preserve.txt"
        marker.write_text("preserve")
        with self.assertRaisesRegex(ValueError, "уже существует"):
            run_batch(dataset, destination, Plan(()), 2)
        self.assertEqual(marker.read_text(), "preserve")

    def test_osu_import_converts_matlab_corners_and_keeps_empty_frame(self):
        source = self.root / "raw" / "00001"
        source.mkdir(parents=True)
        for name in ("frame0001.bmp", "frame0002.bmp"):
            Image.new("L", (32, 24)).save(source / name)
        (source / "groundTruth.txt").write_text("% ground truth\n2\nframe0001.bmp 1 (1 2 20 20)\nframe0002.bmp 0\n")
        output = self.root / "ready"
        import_osu01(self.root / "raw", output, "matlab")
        dataset = Dataset(output)
        self.assertEqual(dataset.load("00001/frame0001").annotations["ir"][0].box, Box(0, 1, 20, 20))
        self.assertEqual(dataset.load("00001/frame0002").annotations["ir"], ())

    def test_paired_import_associates_cvml_frames_by_number(self):
        ir, rgb = self.root / "ir", self.root / "rgb"
        ir.mkdir()
        rgb.mkdir()
        for number in (10, 11, 12):
            Image.new("L", (42, 42)).save(ir / f"thermal{number}.bmp")
            Image.new("RGB", (42, 42)).save(rgb / f"visible{number}.bmp")
        cvml = self.root / "tracks.xml"
        cvml.write_text('<dataset><frame number="0"><objectlist><object id="8"><box xc="9" yc="14" w="8" h="10"/></object></objectlist></frame><frame number="1"><objectlist/></frame></dataset>')
        output = self.root / "ready"
        import_sequence(output, "town", ir, rgb, cvml, 10, "person")
        import_sequence(output, "town2", ir, rgb, cvml, 10, "person", append=True)
        dataset = Dataset(output)
        pair = dataset.load("town/000010")
        self.assertEqual(pair.annotations["ir"][0].box, Box(5, 9, 13, 19))
        self.assertEqual(pair.annotations["rgb"][0].track_id, "8")
        self.assertEqual(dataset.load("town/000011").annotations["ir"], ())
        self.assertIsNone(dataset.load("town/000012").annotations["ir"])
        self.assertIn("town2/000010", dataset.frames)

    def test_metrics_distinguish_exact_detection_and_missing_object(self):
        key = FrameKey("s", "001")
        item = Annotation(key.pair_id, "ir", "person", Box(2, 3, 12, 24))
        truth = {key.pair_id: (item,)}
        perfect = calculate([Detection(key.pair_id, "person", item.box, 0.8)], truth, ("person", "vehicle"))
        self.assertEqual(perfect["mAP@0.5:0.95"], 1)
        self.assertEqual(perfect["recall_by_size"]["small"], 1)
        self.assertIsNone(perfect["recall_by_class"]["vehicle"])
        self.assertEqual(calculate([], truth, ("person",))["mAP@0.5"], 0)

    def test_experiment_uses_disjoint_sequences_and_all_modes(self):
        report = evaluate(self.demo(), 42, test_sequences=("scene_02",))
        self.assertEqual(report["test_sequences"], ["scene_02"])
        self.assertNotIn("scene_02", report["train_sequences"])
        self.assertEqual(set(report["modes"]), {"none", "geometry", "full"})
        self.assertTrue(report["roundtrip_passed"])
        for mode in report["modes"].values():
            self.assertGreaterEqual(mode["metrics"]["mAP@0.5"], 0)
            self.assertLessEqual(mode["metrics"]["mAP@0.5:0.95"], mode["metrics"]["mAP@0.5"])
