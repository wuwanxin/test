"""Shared neural skin, preset animation curves, and model-generated hair bindings."""
from pathlib import Path
import sys,json,copy,struct,hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from _context import B, BASE, CONFIG, ANIMALS

sys.path.insert(0,str(B/'runtime'))
from gltf_io import read_glb,write_glb,accessor,compact
rig=np.load(B/'contracts/common_rig.npz');names=rig['names'].tolist();parents=rig['parents']
preset=CONFIG['binding_preset'];bone_count=len(names)
assert json.loads((B/'reports/tokenrig.json').read_text())['completed']
prediction=np.load(B/'results/predicted_weights.npz')
dist,near=cKDTree(prediction['sampled_vertices']).query(prediction['full_vertices'],k=8)
coeff=1/np.maximum(dist,1e-8);coeff/=coeff.sum(1,keepdims=True)
weight=np.einsum('nk,nkj->nj',coeff,np.maximum(prediction['weights'][near],0))
assert np.all(weight.sum(1)>1e-10);weight/=weight.sum(1,keepdims=True)
cols=prediction['column_names'].tolist()
full=np.zeros((len(weight),bone_count))
for j,name in enumerate(cols):full[:,names.index(name)]=weight[:,j]
top=np.argsort(full,axis=1)[:,-4:][:,::-1]
top_w=np.take_along_axis(full,top,axis=1);retained=top_w.sum(1);top_w/=retained[:,None]
sparse=np.zeros_like(full);np.put_along_axis(sparse,top,top_w,axis=1)
assert np.max(np.abs(sparse.sum(1)-1))<1e-6
src,src_blob=read_glb(B/'references/reference.glb')
source_to_joint={int(node):i for i,node in enumerate(rig['source_nodes'])}
meta=np.load(Path(CONFIG['animallift']['source'])/'assets/hair_map_meta_uvanchor.npz',allow_pickle=True)
groups=[str(x) for x in meta['group_names']]

def obj(path):
    v=[];f=[]
    for line in Path(path).read_text().splitlines():
        items=line.split()
        if not items:continue
        if items[0]=='v':v.append([float(x) for x in items[1:4]])
        if items[0]=='f':f.append([int(x.split('/')[0])-1 for x in items[1:]])
    return np.array(v),np.array(f)

def bind_hair(animal):
    decoded=np.load(B/f'outputs/hair/{animal}_decoded_strands.npz')
    counts={}
    for g,group in enumerate(groups):
        ys,xs=np.where(meta['guide_group_id_map']==g)
        strands=decoded[group]
        assert len(ys)==len(strands)
        valid=np.ptp(strands,axis=1).any(axis=1)
        face=meta['uv_face_index_map'][ys[valid],xs[valid]].astype(int)
        assert np.all(face>=0)
        bary=meta['uv_bary_map'][ys[valid],xs[valid]]
        assert np.max(np.abs(bary.sum(1)-1))<1e-4
        root_weights=np.einsum('nk,nkj->nj',bary,sparse[rig['faces'][face]])
        ids=np.argsort(root_weights,axis=1)[:,-4:][:,::-1]
        values=np.maximum(np.take_along_axis(root_weights,ids,axis=1),0)
        assert np.all(values.sum(1)>0)
        values/=values.sum(1,keepdims=True)
        path=B/'exports'/animal/(group+'.tfxbone')
        with path.open('wb') as out:
            out.write(struct.pack('<I',len(names)))
            for i,name in enumerate(names):
                raw=name.encode();out.write(struct.pack('<II',i,len(raw)+1)+raw+b'\0')
            out.write(struct.pack('<I',len(values)))
            for strand,(j,w) in enumerate(zip(ids,values)):
                out.write(struct.pack('<I',strand))
                for jj,ww in zip(j,w):out.write(struct.pack('<If',int(jj),float(ww)))
        tfx=(B/'exports'/animal/(group+'.tfx')).read_bytes()
        _,count,vps=struct.unpack_from('<fII',tfx)
        assert count==len(values) and vps==32
        counts[group]=count
    return counts

report={'passed':False,'profile':preset['id'],'neural_template_skin_reused':True,
        'manually_created_animation':False,'preset_source':preset['source_label'],
        'rotation_curves_preserved':True,'native_smal_weights_used':False,
        'top4_retained_mass_mean':float(retained.mean()),'top4_retained_mass_min':float(retained.min()),'animals':[]}
for animal in ANIMALS:
    v,f=obj(B/f'outputs/meshes/{animal}_mesh.obj')
    assert v.shape==rig['reference_vertices'].shape and np.array_equal(f,rig['faces'])
    joints=rig['regressor']@v
    joints[rig['auxiliary']]=0
    world=np.repeat(np.eye(4)[None],bone_count,axis=0)
    world[:,:3,:3]=rig['rotations'];world[:,:3,3]=joints
    nodes=[]
    for i,name in enumerate(names):
        local=np.linalg.inv(world[parents[i]])@world[i] if parents[i]>=0 else world[i]
        node={'name':name,'translation':local[:3,3].tolist(),'rotation':Rotation.from_matrix(local[:3,:3]).as_quat().tolist()}
        children=np.where(parents==i)[0].tolist()
        if children:node['children']=children
        nodes.append(node)
    # Split only UV seams, retaining a source vertex index for every exported vertex.
    pairs=np.stack([f.ravel(),rig['faces_uv'].ravel()],axis=1)
    unique,inverse=np.unique(pairs,axis=0,return_inverse=True)
    mapping=unique[:,0]
    normal=np.zeros_like(v)
    cross=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    for k in range(3):np.add.at(normal,f[:,k],cross)
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    texcoord=rig['uv'][unique[:,1]].copy();texcoord[:,1]=1-texcoord[:,1]
    doc={'asset':{'version':'2.0','generator':'AnimalLift + selected preset + TokenRig','copyright':src['asset'].get('copyright',preset['source_label'])+'; rig adapted and clip translations retargeted'},
         'bufferViews':[],'accessors':[],'nodes':nodes,'scene':0,'scenes':[{'nodes':np.flatnonzero(parents<0).tolist()+[bone_count]}],
         'extras':{'animal':animal,'profile':preset['id'],'shared_neural_skin':True,'animation_source':preset['source_label']}}
    binary=bytearray()
    def acc(array,type,component=5126,target=None,bounds=False):
        types={5126:'<f4',5123:'<u2',5125:'<u4'}
        values=np.asarray(array,dtype=types[component])
        binary.extend(b'\0'*(-len(binary)%4));offset=len(binary);binary.extend(values.tobytes())
        view={'buffer':0,'byteOffset':offset,'byteLength':values.nbytes}
        if target:view['target']=target
        doc['bufferViews'].append(view)
        a={'bufferView':len(doc['bufferViews'])-1,'componentType':component,'count':len(values),'type':type}
        if bounds:a.update(min=np.atleast_1d(values.min(0)).tolist(),max=np.atleast_1d(values.max(0)).tolist())
        doc['accessors'].append(a)
        return len(doc['accessors'])-1
    attrs={'POSITION':acc(v[mapping],'VEC3',target=34962,bounds=True),
           'NORMAL':acc(normal[mapping],'VEC3',target=34962),
           'TEXCOORD_0':acc(texcoord,'VEC2',target=34962),
           'JOINTS_0':acc(top[mapping],'VEC4',5123,34962),
           'WEIGHTS_0':acc(top_w[mapping],'VEC4',target=34962)}
    indices=acc(inverse.astype(np.uint32),'SCALAR',5125,34963)
    doc['meshes']=[{'name':animal,'primitives':[{'attributes':attrs,'indices':indices,'material':0}]}]
    doc['nodes'].append({'name':animal+'_mesh','mesh':0,'skin':0})
    inverse_bind=np.linalg.inv(world)
    ibm=acc(np.array([x.flatten(order='F') for x in inverse_bind]),'MAT4')
    doc['skins']=[{'name':preset['id'],'joints':list(range(bone_count)),'skeleton':int(np.flatnonzero(parents<0)[0]),'inverseBindMatrices':ibm}]
    tex=(B/f'outputs/textures/{animal}_uv.png').read_bytes()
    binary.extend(b'\0'*(-len(binary)%4));offset=len(binary);binary.extend(tex)
    doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(tex)})
    doc['images']=[{'bufferView':len(doc['bufferViews'])-1,'mimeType':'image/png'}]
    doc['samplers']=[{'magFilter':9729,'minFilter':9987,'wrapS':10497,'wrapT':10497}]
    doc['textures']=[{'sampler':0,'source':0}]
    doc['materials']=[{'name':'AnimalLift colour','doubleSided':True,'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':0,'roughnessFactor':0.9}}]
    translations_scale=float(np.ptp(v[:,1])/rig['source_mesh_extent'][1])
    doc['animations']=[]
    for source_anim in src['animations']:
        animation={'name':source_anim['name'],'channels':[],'samplers':[]}
        for channel in source_anim['channels']:
            old_node=channel['target']['node'];node=source_to_joint[old_node];path=channel['target']['path']
            source_sampler=source_anim['samplers'][channel['sampler']]
            times=accessor(src,src_blob,source_sampler['input']).ravel()
            values=accessor(src,src_blob,source_sampler['output'])
            assert source_sampler.get('interpolation','LINEAR')=='LINEAR'
            if path=='translation':
                source_rest=np.array(src['nodes'][old_node].get('translation',[0,0,0]))
                delta=values-source_rest
                if parents[node]<0:delta=delta@rig['axis_align'].T
                values=np.array(nodes[node]['translation'])+translations_scale*delta
            else:assert path=='rotation'
            a=acc(times,'SCALAR',bounds=True);out=acc(values,'VEC4' if path=='rotation' else 'VEC3')
            animation['channels'].append({'sampler':len(animation['samplers']),'target':{'node':node,'path':path}})
            animation['samplers'].append({'input':a,'output':out,'interpolation':'LINEAR'})
        doc['animations'].append(animation)
    output=B/'exports'/animal/'character.glb';write_glb(output,doc,bytes(binary))
    static=copy.deepcopy(doc);static.pop('animations',None)
    static['extras']['contains_animation']=False
    static,static_binary=compact(static,bytes(binary))
    write_glb(B/'exports'/animal/'character_static.glb',static,static_binary)
    checked,blob=read_glb(output)
    prim=checked['meshes'][0]['primitives'][0]
    assert np.array_equal(accessor(checked,blob,prim['attributes']['POSITION']),v[mapping].astype(np.float32))
    weights=accessor(checked,blob,prim['attributes']['WEIGHTS_0']);joint_ids=accessor(checked,blob,prim['attributes']['JOINTS_0'])
    assert np.max(np.abs(weights.sum(1)-1))<1e-6
    for old,new in zip(src['animations'],checked['animations']):
        for a,b in zip(old['channels'],new['channels']):
            if a['target']['path']=='rotation':
                va=accessor(src,src_blob,old['samplers'][a['sampler']]['output'])
                vb=accessor(checked,blob,new['samplers'][b['sampler']]['output'])
                assert np.array_equal(va,vb)
    errors=[]
    matrices=world@inverse_bind
    skinmat=np.einsum('nk,nkij->nij',weights,matrices[joint_ids.astype(int)])
    at_rest=np.einsum('nij,nj->ni',skinmat,np.c_[v[mapping],np.ones(len(mapping))])[:,:3]
    assert np.max(np.abs(at_rest-v[mapping]))<1e-6
    np.savez_compressed(B/'exports'/animal/'binding.npz',source_vertex=mapping,joints=joints,world=world,
                        weights_sparse=sparse,mesh_vertices=v,faces=f)
    hair=bind_hair(animal)
    report['animals'].append({'animal':animal,'vertices':len(v),'export_vertices':len(mapping),'triangles':len(f),
        'bone_count':bone_count,'hair_strands':sum(hair.values()),'hair_groups':hair,'translation_scale':translations_scale,
        'rest_skin_error_max':float(np.max(np.abs(at_rest-v[mapping]))),'mesh_preserved':True,
        'animations':[a['name'] for a in checked['animations']], 'output_sha256':hashlib.sha256(output.read_bytes()).hexdigest()})
    print('CHARACTER_EXPORTED',animal,flush=True)
report['passed']=True
np.savez_compressed(B/'results/shared_skin.npz',weights=sparse,joints=top,top_weights=top_w,names=np.array(names))
(B/'reports/export.json').write_text(json.dumps(report,indent=2))
print('EXPORT_VERIFIED',json.dumps(report),flush=True)
