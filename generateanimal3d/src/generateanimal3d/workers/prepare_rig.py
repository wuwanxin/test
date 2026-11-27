"""Fit the selected donor skeleton to the shared AnimalLift template."""
from pathlib import Path
import json, hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from _context import B, CONFIG
from gltf_io import read_glb, accessor

def obj(path):
    vertices, uv, faces, face_uv = [], [], [], []
    for line in Path(path).read_text().splitlines():
        items = line.split()
        if not items: continue
        if items[0] == 'v': vertices.append([float(x) for x in items[1:4]])
        if items[0] == 'vt': uv.append([float(x) for x in items[1:3]])
        if items[0] == 'f':
            vi = [int(x.split('/')[0])-1 for x in items[1:]]
            ti = [int(x.split('/')[1])-1 for x in items[1:]]
            for k in range(1, len(vi)-1):
                faces.append([vi[0], vi[k], vi[k+1]])
                face_uv.append([ti[0], ti[k], ti[k+1]])
    return np.array(vertices), np.array(faces), np.array(uv), np.array(face_uv)

preset = CONFIG['binding_preset']
reference = B / 'references/reference.glb'
v, f, uv, fu = obj(Path(CONFIG['animallift']['source']) / 'assets/reference.obj')
src, blob = read_glb(reference)
skin = src['skins'][0]
ids = skin['joints']
names = [src['nodes'][i]['name'] for i in ids]
parent_nodes = {child: i for i, n in enumerate(src['nodes']) for child in n.get('children', [])}
parents = np.array([ids.index(parent_nodes[i]) if parent_nodes.get(i) in ids else -1 for i in ids])
worlds = np.array([np.linalg.inv(m.reshape(4, 4, order='F')) for m in accessor(src, blob, skin['inverseBindMatrices'])])
positions_source, used = [], np.zeros(len(ids))
for mesh in src['meshes']:
    for primitive in mesh['primitives']:
        attrs = primitive['attributes']
        positions_source.append(accessor(src, blob, attrs['POSITION']))
        if 'WEIGHTS_0' in attrs:
            indices = accessor(src, blob, attrs['JOINTS_0']).astype(int)
            weights = accessor(src, blob, attrs['WEIGHTS_0'])
            np.add.at(used, indices.ravel(), weights.ravel())
pv = np.concatenate(positions_source)
deform = np.flatnonzero(used > 1e-8)
auxiliary = np.flatnonzero(used <= 1e-8)
assert len(deform) > 0 and len(set(names)) == len(names)
# Donors are Y-up / +Z forward; AnimalLift is Y-up / +X forward.
align = np.array([[0., 0, 1], [0, 1, 0], [-1, 0, 0]])
mapped = pv @ align.T
scale = np.ptp(v, axis=0) / np.ptp(mapped, axis=0)
offset = v.min(0)-mapped.min(0)*scale
positions = (worlds[:, :3, 3] @ align.T)*scale+offset
positions[auxiliary] = 0
reg = np.zeros((len(ids), len(v)))
tree = cKDTree(v)
errors = []
for j in deform:
    distance, near = tree.query(positions[j], k=64)
    base = np.exp(-(distance/max(distance[-1], 1e-6))**2); base /= base.sum()
    a = np.vstack([v[near].T, np.ones(64)])
    target = np.r_[positions[j], 1.]
    weights = base+a.T @ np.linalg.pinv(a @ a.T) @ (target-a @ base)
    assert np.abs(weights).max() < 4
    reg[j, near] = weights
    errors.append(np.linalg.norm(reg[j] @ v-positions[j]))
assert max(errors) < 1e-6
rotations = np.array([Rotation.from_matrix(align @ w[:3, :3]).as_matrix() for w in worlds])
deform_ids = {int(old): i for i, old in enumerate(deform)}
deform_parents = []
for old in deform:
    parent = int(parents[old])
    while parent >= 0 and parent not in deform_ids: parent = int(parents[parent])
    deform_parents.append(deform_ids.get(parent, -1))
normals = np.zeros_like(v)
cross = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
for corner in range(3): np.add.at(normals, f[:, corner], cross)
normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
conversion = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
np.savez_compressed(B / 'contracts/common_rig.npz', regressor=reg, reference_vertices=v, faces=f, uv=uv, faces_uv=fu,
    rotations=rotations, parents=parents, names=np.array(names), source_worlds=worlds, source_nodes=np.array(ids),
    axis_align=align, reference_joints=positions, auxiliary=auxiliary, deform=deform, source_mesh_extent=np.ptp(pv,axis=0))
np.savez_compressed(B / 'inputs/mesh_skeleton.npz', vertices=v @ conversion.T, normals=normals @ conversion.T,
    faces=f, joints=positions[deform] @ conversion.T, parents=np.array(deform_parents), names=np.array(names)[deform], axis_conversion=conversion)
profile = {'id': preset['id'], 'status': 'research', 'units': 'meters', 'up': '+Y', 'forward': '+X',
    'source_preset': preset['source_label'], 'joint_count': len(ids), 'deform_joints': len(deform),
    'topology_vertices': len(v), 'topology_triangles': len(f), 'breed_recognized': False,
    'rest_policy': 'Shared names, hierarchy and axes within this preset; joint positions adapted by a fixed vertex regressor.',
    'geometry_fit': 'Coarse bbox alignment and affine regressor; anatomical accuracy not established',
    'bones': [{'name': name, 'parent': None if parents[i] < 0 else names[parents[i]], 'deform': i in deform_ids,
        'reference_bind_position': positions[i].tolist(), 'reference_world_rotation_xyzw': Rotation.from_matrix(rotations[i]).as_quat().tolist()} for i, name in enumerate(names)]}
(B / 'contracts/skeleton.profile.json').write_text(json.dumps(profile, indent=2))
(B / 'reports/rig-preparation.json').write_text(json.dumps({'passed': True, 'preset': preset['id'],
    'regressor_error_max': max(errors), 'source_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
    'bbox_scale': scale.tolist(), 'joint_count': len(ids), 'deform_count': len(deform)}, indent=2))
print('PRESET_RIG_PREPARED', preset['id'], len(ids), len(deform))
