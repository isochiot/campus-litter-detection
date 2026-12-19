"""Check changes in the scoring pipeline independently of any new run or GPU."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from final_metrics import Review, load_case
from project_paths import RESULTS
from train_extended import JOBS


class ExtendedTests(unittest.TestCase):
    def test_inference_and_archive_modes(self):
        import eval_extended

        with patch.object(eval_extended, "run") as run:
            eval_extended.main(["--infer-all", "--device", "0"])
            self.assertEqual(run.call_args_list, [call(k, "0", False) for k in eval_extended.EXPERIMENTS])
            run.reset_mock()
            eval_extended.main(["--from-archive"])
            self.assertEqual(run.call_args_list, [call(k, "0", True) for k in eval_extended.EXPERIMENTS])
            run.reset_mock()
            eval_extended.main(["e9_tta", "--device", "cpu"])
            run.assert_called_once_with("e9_tta", "cpu", False)
            run.reset_mock()
            for args in ([], ["--infer-all", "--from-archive"], ["--infer-all", "e9_tta"]):
                with self.subTest(args=args), patch("sys.stderr"), self.assertRaises(SystemExit):
                    eval_extended.main(args)
            run.assert_not_called()

    def test_prior_archive(self):
        output = RESULTS / "final"
        gt, boxes = load_case("source", "test", dataset="e5_1", out=output)
        self.assertEqual(len(gt["images"]), 206)
        original = json.loads((output / "metrics.json").read_text())["source"]
        self.assertEqual(Review(gt, boxes).point(), original["fixed"])
        validation, candidates = load_case("source", "val", dataset="e5_1", out=output)
        self.assertEqual(len(validation["images"]), 197)
        self.assertEqual(Review(validation, candidates).select()[0], original["validation"]["selected"])

    def test_e7_budget(self):
        config = JOBS["e7_n100"]
        self.assertEqual(config["initial"], "weights/yolo11n.pt")
        self.assertEqual((config["epochs"], config["batch"], config["imgsz"]), (100, 16, 640))

    def test_mined_backgrounds_are_training_only(self):
        from prepare_negatives import backgrounds

        labels = json.loads((RESULTS / "final/ground_truth/e5_1/gt_coco_train.json").read_text())
        images = {r["id"]: r for r in labels["images"]}
        annotations = {}
        for mark in labels["annotations"]:
            annotations.setdefault(mark["image_id"], []).append(mark["bbox"])
        kept = json.loads((RESULTS / "extended/negatives.json").read_text())["reviewed_backgrounds"]
        manifest = json.loads((ROOT / "configs/splits/negatives.json").read_text())
        self.assertEqual([x["id"] for x in kept], manifest["keep"])
        self.assertEqual(len(set(manifest["keep"])), len(kept))
        for record in kept:
            im = images[record["id"]]
            self.assertEqual(record["image"], im["file_name"])
            options = backgrounds(im["width"], im["height"], annotations[im["id"]])
            self.assertIn(tuple(record["crop"]), set(options))

    def test_update_budget(self):
        from math import ceil

        sizes = {"control20": 1095, "e10_tiles": 2190, "e11_p2": 1095, "e12_paste": 2190, "e13_neg": 1225}
        for job, n in sizes.items():
            args = JOBS[job]
            batches = args["epochs"] * ceil(n / args["batch"])
            self.assertLess(abs(batches - 1380), 15)
            self.assertEqual(args["initial"], "runs/final/source/weights/best.pt")


if __name__ == "__main__":
    unittest.main()
