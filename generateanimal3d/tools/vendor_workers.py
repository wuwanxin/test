"""One-time migration of the verified experiment into parameterized fixed adapters."""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
trial = root.parent / "demo-4.0-model-create/quadruped-animallift-20261126"
out = root / "src/generateanimal3d/workers"
out.mkdir(exist_ok=True)
for name in ("prepare_rig", "run_template_tokenrig", "decode_fur", "export_characters", "gltf_io"):
    text = (trial / "runtime" / (name + ".py")).read_text(encoding="utf-8-sig")
    if name == "prepare_rig":
        text = text.replace("B=Path(__file__).resolve().parents[1];ROOT=B.parent", "from _context import B, BASE, CONFIG, ANIMALS\nROOT=B.parent")
        text = text.replace("REF=ROOT/'humanoid-pet/animallift-validation-20261126/source/AnimalLift-5d364cfc06d65e18cfa18f94a5883641075d862f/assets/reference.obj'", "REF=Path(CONFIG['animallift']['source'])/'assets/reference.obj'")
    elif name != "gltf_io":
        text = text.replace("B=Path('/data/codex-research/quadruped-animallift-20261126')", "from _context import B, BASE, CONFIG, ANIMALS")
        text = text.replace("BASE=Path('/data/codex-research/animallift-pet-20261126')", "")
    text = text.replace("SOURCE=Path('/data/codex-research/skintokens-pet-20261126/pinned-source')", "SOURCE=Path(CONFIG['tokenrig']['source'])")
    text = text.replace("CUDA_VISIBLE_DEVICES='1',", "")
    text = text.replace("for animal in ['cat','dog']:", "for animal in ANIMALS:")
    text = text.replace("BASE/'source/AnimalLift-5d364cfc06d65e18cfa18f94a5883641075d862f'", "Path(CONFIG['animallift']['source'])")
    text = text.replace("BASE/'source/AnimalLift-5d364cfc06d65e18cfa18f94a5883641075d862f/assets/hair_map_meta_uvanchor.npz'", "Path(CONFIG['animallift']['source'])/'assets/hair_map_meta_uvanchor.npz'")
    text = text.replace("BASE/'runtime'", "Path(CONFIG['tressfx_exporter']).parent")
    text = text.replace("'gpu':0", "'gpu':os.environ.get('CUDA_VISIBLE_DEVICES')")
    text = text.replace("gpu=1", "gpu=os.environ.get('CUDA_VISIBLE_DEVICES')")
    if name == "export_characters":
        old = "output=B/'exports'/animal/'character.glb';write_glb(output,doc,bytes(binary))"
        new = """output=B/'exports'/animal/'character.glb';write_glb(output,doc,bytes(binary))
    static=copy.deepcopy(doc);static.pop('animations',None)
    static['extras']['contains_animation']=False
    write_glb(B/'exports'/animal/'character_static.glb',static,bytes(binary))"""
        assert old in text
        text = text.replace(old, new)
    (out / (name + ".py")).write_text(text, encoding="utf-8")
for name in ("project.godot", "Main.tscn", "PetResearch.gd"):
    shutil.copyfile(trial / "godot" / name, root / "resources/godot" / name)
path = root / "resources/godot/PetResearch.gd"
text = path.read_text(encoding="utf-8-sig")
text = text.replace('var mode := "pair"', 'var mode := "pair"\nvar subject_ids: Array = []')
text = text.replace('func _ready() -> void:', 'func _ready() -> void:\n\tsubject_ids = JSON.parse_string(FileAccess.get_file_as_string("res://subjects.json"))')
text = text.replace('\t\t_add_actor("cat",-right*0.64,false)\n\t\t_add_actor("dog",right*0.64,false)', '\t\tfor i in subject_ids.size():\n\t\t\t_add_actor(str(subject_ids[i]),right*(float(i)-float(subject_ids.size()-1)/2.0)*1.28,false)')
text = text.replace('"Photo CAT (left) / Photo DOG (right) | existing Fox presets\\n1 Survey  2 Walk  3 Run  H fur on/off"', '" / ".join(subject_ids)+" | existing Fox presets\\n1 Survey  2 Walk  3 Run  H fur on/off"')
text = text.replace('"CAT (left) / DOG (right)" if mode == "pair"', '" / ".join(subject_ids) if mode == "pair"')
path.write_text(text, encoding="utf-8")
print("Migrated five fixed workers and Godot project")
