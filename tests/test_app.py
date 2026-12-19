"""Offline tests for the review interface, with no trained weights or server."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from app import CAMPUS_WEIGHTS, Profile, annotate, parse_options, predict, profiles, summary


class AppTests(unittest.TestCase):
    def test_thresholds_and_review_are_applied_before_rounding(self):
        photo = Image.new("RGB", (480, 280), "white")
        detections = [
            ("Bottle cap", 0.25, (10, 45, 70, 65)),
            ("Bottle", 0.2499, (50, 110, 90, 130)),
            ("Cigarette", 0.4999, (90, 160, 220, 180)),
            ("Litter", 0.5, (250, 10, 290, 35)),
        ]
        marked, rows = annotate(photo, detections, 0.25)
        self.assertEqual([row[1] for row in rows], ["垃圾", "烟头", "瓶盖"])
        self.assertEqual([row[3] for row in rows], ["较高分", "需复核", "需复核"])
        self.assertIn("共 3 个候选框", summary(rows))
        self.assertIn("需复核 2", summary(rows))
        self.assertEqual(marked.size, photo.size)
        self.assertEqual(photo.getpixel((10, 45)), (255, 255, 255))
        self.assertNotEqual(photo.getpixel((10, 45)), marked.getpixel((10, 45)))
        self.assertEqual(photo.getpixel((50, 110)), marked.getpixel((50, 110)))

    def test_zero_detections(self):
        photo = Image.new("RGB", (200, 150))
        marked, rows = annotate(photo, [], 0.25)
        self.assertEqual(rows, [])
        self.assertEqual(photo.tobytes(), marked.tobytes())
        self.assertIn("未检出", summary(rows))
        self.assertNotEqual(summary(), summary(rows))

    def test_profiles_from_file_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "source.pt"
            weights.touch()
            config = Path(tmp) / "app.json"
            config.write_text(
                json.dumps(
                    {
                        "weights": str(weights),
                        "imgsz": 1280,
                        "threshold": 0.12,
                        "adapted": str(weights),
                        "adapted_threshold": 0.36,
                        "classes": str(weights),
                        "broad": str(weights),
                        "broad_imgsz": 640,
                        "broad_threshold": 0.4,
                    }
                )
            )
            models = profiles(config, threshold=0.28)
            self.assertEqual(models["单类检测"], Profile(weights, 1280, 0.28))
            self.assertEqual(models["航拍瓶子"].threshold, 0.36)
            self.assertTrue(models["航拍瓶子"].bottle_only)
            self.assertIn("十类识别", models)
            self.assertEqual(models["六类识别"], Profile(weights, 640, 0.4))
            with self.assertRaises(FileNotFoundError):
                profiles(config, weights=Path(tmp) / "missing.pt")

    @patch("app.load_model")
    def test_campustaco_keeps_e9_default_and_adds_repeat(self, loader):
        self.assertTrue(CAMPUS_WEIGHTS.as_posix().endswith("/runs/campustaco_final/repeat/weights/last.pt"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e9 = root / "e9.pt"
            e9.touch()
            config = root / "extended.json"
            settings = {name: str(e9) for name in ("weights", "adapted", "classes", "broad")}
            settings.update(imgsz=1280, threshold=0.475, augment=True, broad_imgsz=640, broad_threshold=0.3)
            config.write_text(json.dumps(settings))
            repeat = root / "last.pt"
            with patch("app.EXTENDED_CONFIG", config), patch("app.CAMPUS_WEIGHTS", repeat):
                _, extended = parse_options(["--extended"])
                self.assertNotIn("本校微调", extended)
                settings["broad"] = str(root / "missing.pt")
                config.write_text(json.dumps(settings))
                _, default = parse_options([])
                self.assertEqual(default["单类检测"], extended["单类检测"])
                self.assertNotIn("六类识别", default)
                config.write_text(json.dumps({**settings, "broad": str(e9)}))
                with self.assertRaisesRegex(FileNotFoundError, "repeat"):
                    parse_options(["--campustaco"])
                repeat.touch()
                _, campus = parse_options(["--campustaco"])
                self.assertEqual(next(iter(campus)), "单类检测")
                self.assertEqual(campus["单类检测"], Profile(e9, 1280, 0.475, augment=True))
                self.assertEqual(campus, {**extended, "本校微调": Profile(repeat, 1280, 0.475, augment=True)})
                _, custom = parse_options(
                    ["--extended", "--campustaco", "--weights", str(e9), "--imgsz", "640", "--threshold", "0.2"]
                )
                self.assertEqual(custom["单类检测"], Profile(e9, 640, 0.2))
                self.assertEqual(custom["本校微调"], campus["本校微调"])
                model = loader.return_value
                result = model.predict.return_value.__getitem__.return_value
                result.boxes.data.cpu.return_value.tolist.return_value = []
                predict(Image.new("RGB", (32, 32)), campus["本校微调"], "cpu")
                loader.assert_called_once_with(repeat)
                options = model.predict.call_args.kwargs
                self.assertEqual((options["imgsz"], options["augment"], options["device"]), (1280, True, "cpu"))
                self.assertIn(options.get("quantize"), (None, 32))

    @patch("app.load_model")
    def test_model_class_ids_are_checkpoint_specific(self, loader):
        model = loader.return_value
        result = model.predict.return_value.__getitem__.return_value
        result.names = {0: "Can", 1: "Other"}
        result.boxes.data.cpu.return_value.tolist.return_value = [[1, 2, 3, 4, 0.6, 1]]
        rows = predict(Image.new("RGB", (16, 16)), Profile(Path("x.pt"), 640, 0.25), "cpu")
        self.assertEqual(rows, [("Other", 0.6, (1, 2, 3, 4))])
        self.assertFalse(model.predict.call_args.kwargs["rect"])
        self.assertEqual(model.predict.call_args.kwargs["conf"], 0.001)
        result.names = {0: "litter"}
        result.boxes.data.cpu.return_value.tolist.return_value = [[1, 2, 3, 4, 0.6, 0]]
        adapted = Profile(Path("adapt.pt"), 640, 0.2, bottle_only=True)
        self.assertEqual(predict(Image.new("RGB", (16, 16)), adapted, "cpu")[0][0], "Bottle")


if __name__ == "__main__":
    unittest.main()
