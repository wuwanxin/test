import copy
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generateanimal3d import routing, storage, workflow, contracts


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "donor.glb"; self.source.write_bytes(b"donor")
        self.cat = {"id":"cat_v1", "species":"cat", "adapter":"shared_topology_v2", "status":"enabled_research",
            "reference_glb":str(self.source), "reference_sha256":storage.digest(self.source), "preview_clips":["Idle","Walk","Run"],
            "morphology_ranges":{"length_height":[1.2,2.2],"width_height":[.2,.8]}}
        self.dog = {**copy.deepcopy(self.cat), "id":"dog_v1", "species":"dog", "morphology_ranges":{"length_height":[1.95,2.8],"width_height":[.25,.65]}}
        self.catalog = {"schema_version":1,"fallback":"error","presets":[self.cat,self.dog]}

    def tearDown(self): self.tmp.cleanup()

    def detection(self, label=17, score=.9, box=None):
        return {"label":label,"score":score,"box":box or [0,0,100,100]}

    def fails(self, code, func, *args, **kwargs):
        with self.assertRaises(routing.RoutingError) as raised: func(*args, **kwargs)
        self.assertEqual(raised.exception.code, code)

    def test_species_recognition_and_uncertainty(self):
        self.assertEqual(routing.classify([self.detection()])["species"], "cat")
        self.assertEqual(routing.classify([self.detection(18)])["species"], "dog")
        self.assertIsNone(routing.classify([self.detection()])["breed"])
        self.fails("RECOGNITION_UNCERTAIN", routing.classify, [])
        self.fails("RECOGNITION_UNCERTAIN", routing.classify, [self.detection(score=.23)])
        self.fails("UNSUPPORTED_SPECIES", routing.classify, [self.detection(19)])
        self.fails("RECOGNITION_UNCERTAIN", routing.classify, [self.detection(score=.9), self.detection(18,.85)])
        self.fails("AMBIGUOUS_TARGET", routing.classify, [self.detection(),self.detection(18,.8,[200,0,300,100])])

    def test_matches_species_and_body_not_breed_name(self):
        choice, _ = routing.choose(self.catalog,"cat",{"length_height":1.7,"width_height":.4})
        self.assertEqual(choice["id"],"cat_v1")
        choice, _ = routing.choose(self.catalog,"dog",{"length_height":2.1,"width_height":.5})
        self.assertEqual(choice["id"],"dog_v1")
        self.fails("MORPHOLOGY_MISMATCH", routing.choose,self.catalog,"dog",{"length_height":1.7,"width_height":.5})
        self.fails("MORPHOLOGY_MISMATCH", routing.choose,self.catalog,"dog",{"length_height":float('nan'),"width_height":.5})
        self.fails("NO_AVAILABLE_PRESET",routing.choose,self.catalog,"dog",{"length_height":2.1,"width_height":.5},"cat_v1")

    def test_absent_disabled_and_ambiguous_presets_fail(self):
        self.fails("NO_AVAILABLE_PRESET",routing.candidates,{**self.catalog,"presets":[]},"cat")
        catalog=copy.deepcopy(self.catalog);catalog["presets"][0]["status"]="downloaded_only"
        self.fails("NO_AVAILABLE_PRESET",routing.candidates,catalog,"cat")
        catalog=copy.deepcopy(self.catalog);catalog["presets"].append({**self.cat,"id":"cat_v2"})
        self.fails("AMBIGUOUS_PRESET",routing.choose,catalog,"cat",{"length_height":1.7,"width_height":.4})

    def test_frozen_references_and_no_fox_fallback(self):
        file=self.root/"registry.json";storage.write(file,self.catalog)
        job=self.root/"job";(job/"references").mkdir(parents=True)
        frozen=routing.freeze_catalog(job,file)
        self.assertFalse((job/"references/Fox.glb").exists())
        self.assertEqual(storage.digest(job/frozen["presets"][0]["reference_glb"]),storage.digest(self.source))
        self.source.write_bytes(b"changed")
        self.fails("PRESET_ASSET_INVALID",routing.freeze_catalog,job,file)

    def test_recognition_failure_stops_before_generation(self):
        image=self.root/"photo.jpg";image.write_bytes(b"test")
        registry=self.root/"registry.json";storage.write(registry,self.catalog)
        config=self.root/"config.json";storage.write(config,{"runs_dir":str(self.root/"runs"),"preset_registry":str(registry)})
        spec=self.root/"spec.json";storage.write(spec,{"schema_version":1,"subjects":[{"id":"pet","photo":str(image)}]})
        job=workflow.create(config,spec)
        called=[]
        def fail(stage,root,task):
            called.append(stage)
            raise routing.RoutingError("RECOGNITION_UNCERTAIN","test uncertain")
        with patch.object(workflow,"dispatch",fail),patch.object(workflow,"implementation",return_value="test"):
            self.fails("RECOGNITION_UNCERTAIN",workflow.run,job)
        state=storage.read(job/"state.json")
        self.assertEqual(called,["recognition"])
        self.assertEqual(state["status"],"failed")
        self.assertEqual(state["stages"]["recognition"]["attempts"],1)
        self.assertEqual(state["stages"]["recognition"]["error_code"],"RECOGNITION_UNCERTAIN")
        self.assertEqual(storage.read(job/"reports/routing-error.json")["code"],"RECOGNITION_UNCERTAIN")
        self.assertFalse((job/"references/Fox.glb").exists())

    def test_legacy_profile_is_not_silently_accepted(self):
        image=self.root/"photo.jpg";image.touch()
        with self.assertRaises(ValueError):
            contracts.validate_spec({"schema_version":1,"profile":"animallift_fox_quadruped_v1","subjects":[{"id":"pet","photo":str(image)}]})

    def test_export_output_does_not_invalidate_skinning(self):
        image=self.root/"photo.jpg";image.write_bytes(b"photo")
        registry=self.root/"registry.json";storage.write(registry,self.catalog)
        config=self.root/"config.json";storage.write(config,{"runs_dir":str(self.root/"runs"),"preset_registry":str(registry)})
        spec=self.root/"spec.json";storage.write(spec,{"schema_version":1,"subjects":[{"id":"pet","photo":str(image)}]})
        job=workflow.create(config,spec)
        original_outputs=workflow.stage_outputs
        called=[]
        def dispatch(stage,root,task):
            called.append(stage)
            if stage=="skinning":
                for relative in ("bindings/cat_v1/results/predicted_weights.npz","bindings/cat_v1/results/model_condition.npz","bindings/cat_v1/reports/tokenrig.json"):
                    path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b"skin result")
            else:
                (root/(stage+".out")).write_text(stage)
            if stage=="export":
                (root/"bindings/cat_v1/results/shared_skin.npz").write_bytes(b"later export output")
            return True
        def outputs(root,stage):
            return original_outputs(root,stage) if stage=="skinning" else [root/(stage+".out")]
        with patch.object(workflow,"dispatch",dispatch),patch.object(workflow,"stage_outputs",outputs),patch.object(workflow,"implementation",return_value="test"):
            workflow.run(job)
            called.clear()
            workflow.run(job)
            self.assertEqual(called,[])


if __name__ == '__main__': unittest.main()
