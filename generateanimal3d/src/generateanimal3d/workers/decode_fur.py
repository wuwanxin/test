from pathlib import Path
import sys,json,numpy as np,bpy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from _context import B, BASE, CONFIG, ANIMALS

sys.path.insert(0,str(Path(CONFIG['animallift']['source'])))
sys.path.insert(0,str(Path(CONFIG['tressfx_exporter']).parent))
import load_blender as up
import tressfx_blender_export as tfx
report={'completed':False,'hand_authored_groom':False,'extra_undercoat':False,'animals':[]}
for animal in ANIMALS:
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    mesh=up.import_obj_as_mesh(str(B/f'outputs/meshes/{animal}_mesh.obj'),animal)
    groups,strands,samples=up.decode_hair_map_npz(str(B/f'outputs/hair/{animal}_hair.npz'),
        str(Path(CONFIG['animallift']['source'])/'assets/hair_map_meta_uvanchor.npz'),mesh)
    np.savez_compressed(B/f'outputs/hair/{animal}_decoded_strands.npz',**strands)
    folder=B/'exports'/animal;folder.mkdir(parents=True,exist_ok=True)
    exported=[]
    for name in groups:
        array=strands[name]
        obj=up.build_curve_object_from_strands(name,array,up.compute_root_uvs(array[:,0],mesh),mesh)
        level,message=tfx.export_hair(bpy.context,obj,str(folder/(name+'.tfx')),32,False)
        assert level=='INFO',message
        exported.append(message)
    report['animals'].append({'animal':animal,'guide_slots':sum(len(a) for a in strands.values()),'points':samples,'exported':exported})
    print('FUR_EXPORTED',animal,flush=True)
report['completed']=True
(B/'reports/fur.json').write_text(json.dumps(report,indent=2))
