"""Check that a new fit cannot reuse predictions or change the published protocol."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import retrain


class RetrainTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "runs/new"
        self.e9 = self.root / "e9.pt"
        self.e9.write_bytes(b"new checkpoint")
        self.plan = json.loads((retrain.ROOT / retrain.PROTOCOL).read_text())
        for name in ("tools", "CampusTACO", "results/campustaco_final", "results/extended"):
            (self.root / name).mkdir(parents=True)
        (self.root / "CampusTACO/annotations.json").write_text("{}")
        (self.root / "results/extended/app.json").write_text("{}")
        for rel in self.plan["frozen_inputs"]:
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(rel)
            self.plan["frozen_inputs"][rel] = retrain.sha(p)
        self.spec = self.root / retrain.PROTOCOL
        self.spec.write_text(json.dumps(self.plan))
        self.digest = retrain.sha(self.spec)
        (self.root / "results/campustaco_final/protocol.sha256").write_text(self.digest)
        root = patch.object(retrain, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        retrain.initialize(self.work, self.e9)
        self.assertFalse((self.work / retrain.PILOT).exists())
        for rel in self.plan["frozen_inputs"]:
            if not rel.startswith("configs/"):
                p = self.work / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("new scores" if rel == retrain.PILOT else rel)

    def test_fresh_lock_preserves_protocol_and_tracks_new_inputs(self):
        retrain.freeze(self.work)
        spec = self.work / retrain.PROTOCOL
        new = json.loads(spec.read_text())
        self.assertEqual(new["source_sha256"], retrain.sha(self.e9))
        self.assertEqual(new["frozen_inputs"][retrain.PILOT], retrain.sha(self.work / retrain.PILOT))
        self.assertEqual(retrain.sha(self.spec), self.digest)
        for key in ("train", "train_ids", "test_ids", "methods", "modes", "inference", "evaluation"):
            self.assertEqual(new[key], self.plan[key])
        lock = self.work / "results/campustaco_final/protocol.sha256"
        self.assertEqual(lock.read_text().split()[0], retrain.sha(spec))
        with self.assertRaises(ValueError):
            retrain.freeze(self.work)
        with self.assertRaises(FileExistsError):
            retrain.initialize(self.work, self.e9)

    def test_changed_split_is_rejected_before_fitting(self):
        (self.work / "configs/splits/campustaco_v03.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "campustaco_v03"):
            retrain.freeze(self.work)
        self.assertFalse((self.work / "results/campustaco_final").exists())
