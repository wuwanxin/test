import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generateanimal3d import agent, adapters, contracts, rendering, storage, workflow, routing


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_paths_integrity_and_atomic_state(self):
        storage.write(self.root / "data.json", {"status": "你好"})
        self.assertEqual(storage.read(self.root / "data.json")["status"], "你好")
        records = storage.inventory(self.root, [self.root / "data.json"])
        self.assertTrue(storage.verify(self.root, records))
        (self.root / "data.json").write_text("corrupt")
        self.assertFalse(storage.verify(self.root, records))
        for value in ("../outside", str(self.root.resolve())):
            with self.assertRaises(ValueError):
                storage.inside(self.root, value)

    def test_lock_exclusion_and_release(self):
        with storage.lock(self.root / "lock"):
            with self.assertRaises(storage.BusyError):
                with storage.lock(self.root / "lock"):
                    pass
        with storage.lock(self.root / "lock"):
            pass

    def test_model_review_cannot_execute_actions(self):
        good = {"verdict": "needs_review", "findings": [{"subject": "cat", "area": "fur", "severity": "warning", "description": "rough"}]}
        self.assertEqual(contracts.validate_visual_review(good, ["cat"]), good)
        for mutate in (lambda v: v.update(command="rm -rf /"), lambda v: v["findings"][0].update(subject="unknown"), lambda v: v.update(verdict="approved")):
            value = copy.deepcopy(good)
            mutate(value)
            with self.assertRaises(ValueError):
                contracts.validate_visual_review(value, ["cat"])
        self.assertEqual(agent.repair("fur", 1, "timed out")["action"], "retry_same_stage")
        self.assertEqual(agent.repair("fur", 2, "timed out")["action"], "stop_for_review")
        self.assertEqual(agent.repair("fur", 1, "bad identity")["action"], "stop_for_review")

    def test_resume_and_corruption_invalidation(self):
        photo = self.root / "photo.jpg"; photo.write_bytes(b"input")
        preset = self.root / "cat.glb"; preset.write_bytes(b"preset")
        registry = self.root / "presets.json"
        storage.write(registry, {"schema_version": 1, "fallback": "error", "presets": [{
            "id": "cat_v1", "species": "cat", "adapter": "shared_topology_v2", "status": "enabled_research",
            "reference_glb": str(preset), "reference_sha256": storage.digest(preset), "preview_clips": ["Idle", "Walk", "Run"],
            "morphology_ranges": {"length_height": [1, 3]}}]})
        config = self.root / "config.json"
        spec = self.root / "spec.json"
        storage.write(config, {"runs_dir": str(self.root / "runs"), "preset_registry": str(registry)})
        storage.write(spec, {"schema_version": 1, "subjects": [{"id": "cat", "species": "cat", "photo": str(photo)}]})
        job = workflow.create(config, spec)
        called = []
        def dispatch(stage, root, task):
            called.append(stage)
            (root / (stage + ".out")).write_text(stage)
            return True
        def outputs(root, stage):
            return [root / (stage + ".out")]
        with patch.object(workflow, "dispatch", dispatch), patch.object(workflow, "stage_outputs", outputs), patch.object(workflow, "implementation", return_value="test-version"):
            self.assertEqual(workflow.run(job)["status"], "completed_with_findings")
            self.assertEqual(called, list(agent.STAGES))
            called.clear()
            workflow.run(job)
            self.assertEqual(called, [])
            (job / "skinning.out").write_text("changed")
            workflow.run(job)
            self.assertEqual(called, list(agent.STAGES[agent.STAGES.index("skinning"):]))
            (job / "inputs/cat_original.jpg").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Original input"):
                workflow.run(job)

    def test_render_wait_resume_and_stale_submission(self):
        root = self.root
        storage.write(root / "render_request.json", {"request_id": "new", "package_sha256": "sha"})
        self.assertFalse(rendering.dispatch(root, {}))
        storage.write(root / "render_submission/result.json", {"request_id": "old", "package_sha256": "sha"})
        with self.assertRaisesRegex(ValueError, "Stale"):
            rendering.dispatch(root, {})

    def test_gpu_leases_obey_allowlist_and_busy_lock(self):
        config = {"gpu": {"allowed": [2], "lock_dir": str(self.root), "minimum_free_mib": 20000}}
        with patch.object(subprocess, "check_output", return_value="30000\n") as query:
            with adapters.gpu_lease(config) as selected:
                self.assertEqual(selected, "2")
                with self.assertRaises(storage.BusyError):
                    with adapters.gpu_lease(config):
                        pass
            self.assertIn("--id=2", query.call_args.args[0])
        with patch.object(subprocess, "check_output", return_value="1000\n"):
            with self.assertRaises(storage.BusyError):
                with adapters.gpu_lease(config):
                    pass

    def test_complete_renderer_evidence_and_corrupt_upload(self):
        root = self.root
        subject = {"animal": "cat", "bones": ["bone_" + str(i) for i in range(24)]}
        storage.write(root / "contracts/skeleton.profile.json", {"bones": [{"name": n} for n in subject["bones"]]})
        storage.write(root / "render_request.json", {"request_id": "new", "package_sha256": "sha", "subjects": ["cat"], "clips": ["Walk"], "expected_bones": {"cat":subject["bones"]}})
        submission = root / "render_submission"
        storage.write(submission / "worker-report.json", {"passed": True, "subjects": [{**subject,"bones":list(reversed(subject["bones"]))}], "hair_nodes": 7,
            "motion": {"Walk": {"changed_bones": [2], "frames": 45}}})
        for name in ("captures/01_body_rest.png", "captures/02_rig_rest.png", "captures/03_fur_rest.png", "preview/walk.gif"):
            path = submission / name; path.parent.mkdir(exist_ok=True); path.write_bytes(b"evidence")
        artifacts = storage.inventory(submission, list(submission.rglob("*.json")) + list(submission.rglob("*.png")) + list(submission.rglob("*.gif")))
        storage.write(submission / "result.json", {"request_id": "new", "package_sha256": "sha", "passed": True, "artifacts": artifacts})
        self.assertTrue(rendering.dispatch(root, {}))
        (submission / "preview/walk.gif").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "integrity"):
            rendering.dispatch(root, {})

    def test_visual_service_output_is_validated(self):
        from io import BytesIO
        root = self.root
        photos = root / "inputs"; photos.mkdir()
        (photos / "cat.jpg").write_bytes(b"photo")
        captures = root / "render_result/captures"; captures.mkdir(parents=True)
        for name in ("01_body_rest", "02_rig_rest", "03_fur_rest", "Walk_000", "Walk_003", "Walk_006", "Walk_009"):
            (captures / (name + ".png")).write_bytes(b"preview")
        value = {"verdict": "has_issues", "findings": [{"subject": "cat", "area": "identity", "severity": "warning", "description": "face differs"}]}
        raw = {"choices": [{"message": {"content": json.dumps(value)}}]}
        task = {"job_dir": str(root), "spec": {"subjects": [{"id": "cat", "photo": "inputs/cat.jpg"}]}}
        config = {"vision": {"endpoint": "http://127.0.0.1/v1/chat/completions", "model": "test"}}
        with patch.object(agent.urllib.request, "urlopen", return_value=BytesIO(json.dumps(raw).encode())):
            result = agent.vision_review(task, config)
        self.assertEqual(result["verdict"], "has_issues")
        self.assertTrue((root / "reports/vision-raw.json").is_file())

    def test_timeout_kills_worker(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            adapters.execute([sys.executable, "-c", "import time; time.sleep(60)"], self.root / "log", .2)
        adapters.execute([sys.executable, "-c", "print('ok')"], self.root / "log", 5)
        self.assertIn("ok", (self.root / "log").read_text())

    def test_unsafe_subject_ids_rejected(self):
        photo = self.root / "photo.jpg"; photo.touch()
        for name in ("../cat", "cat;id", "Cat", "a/b"):
            with self.assertRaises(ValueError):
                contracts.validate_spec({"schema_version": 1, "subjects": [{"id": name, "species": "cat", "photo": str(photo)}]})


if __name__ == "__main__":
    unittest.main()
