import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generateanimal3d import model_build, storage, workflow


class ModelBuildTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        assets = base / "assets"
        assets.mkdir()
        for file in ("photo.jpg", "reference.obj", "barc.pkl"):
            (base / file).write_text(file)
        (assets / "hair_map_meta_uvanchor.npz").write_bytes(b"hair anchors")
        config = base / "config.json"
        storage.write(config, {"runs_dir": str(base / "runs"), "animallift": {"source": str(base)},
                               "model_build": {"reference_obj": str(base / "reference.obj"),
                                               "smal_parameters": str(base / "barc.pkl")}})
        spec = base / "spec.json"
        storage.write(spec, {"schema_version": 1, "subjects": [{"id": "pet", "photo": str(base / "photo.jpg")}]})
        self.job = workflow.create(config, spec)

    def test_groom_and_rig_have_independent_recovery(self):
        called = []

        def dispatch(stage, root, task):
            called.append(stage)
            (root / (stage + ".out")).write_text(stage)
            return True

        def outputs(root, stage, task):
            return [root / (stage + ".out")]

        with patch.object(workflow, "dispatch", dispatch), patch.object(model_build, "outputs", outputs):
            state = workflow.run(self.job)
            self.assertEqual(state["status"], "completed")
            self.assertEqual(called, list(model_build.MODULES))
            self.assertEqual(state["stages"]["export"]["module"], "M10")
            called.clear()
            (self.job / "skinning.out").write_text("changed")
            workflow.run(self.job)
            self.assertEqual(called, ["skinning", "export"])
            called.clear()
            (self.job / "fur.out").write_text("changed")
            workflow.run(self.job)
            self.assertEqual(called, ["fur", "export"])

    def test_rejects_modified_frozen_hair_anchors(self):
        target = self.job / "references/hair-map-meta.npz"
        target.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "REFERENCE_ASSET_INVALID"):
            workflow.run(self.job)
