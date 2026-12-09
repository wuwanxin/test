import { AnimationClip, QuaternionKeyframeTrack, VectorKeyframeTrack, Vector3 } from 'three';

export function createRunClip(body, model, profile, motion) {
  if (!body || profile !== motion.profile) throw new Error("Preset skeleton profile mismatch");
  const joints = motion.names.map(name => body.skeleton.getBoneByName(name));
  if (joints.length !== body.skeleton.bones.length || joints.some((joint, index) =>
    !joint || (index === 0 ? joint.parent?.isBone : joint.parent !== joints[motion.parents[index]]))) {
    throw new Error("Preset joint names or hierarchy mismatch");
  }
  const cycles = motion.times;
  const duration = cycles.at(-1) + cycles[1] - cycles[0];
  const times = [...cycles, duration];
  const tracks = joints.map((joint, index) => new QuaternionKeyframeTrack(
    joint.uuid + ".quaternion", times,
    [...motion.rotations, motion.rotations[0]].flatMap(frame => frame[index])
  ));
  const root = joints[0];
  const bindPosition = root.position.clone();
  const bindRotations = joints.map(joint => joint.quaternion.clone());
  const vertices = body.geometry.attributes.position;
  const point = new Vector3();
  const extent = () => {
    let low = Infinity, high = -Infinity;
    for (let vertex = 0; vertex < vertices.count; vertex++) {
      point.fromBufferAttribute(vertices, vertex);
      body.applyBoneTransform(vertex, point);
      low = Math.min(low, point.y);
      high = Math.max(high, point.y);
    }
    return {low, high};
  };

  model.updateMatrixWorld(true);
  const ground = extent();
  const height = ground.high - ground.low;
  const rootPositions = [];
  try {
    // Keep the existing limb geometry and fit the in-place cycle to its own ground level.
    motion.rotations.forEach((frame, index) => {
      joints.forEach((joint, j) => joint.quaternion.fromArray(frame[j]));
      model.updateMatrixWorld(true);
      rootPositions.push(bindPosition.x, bindPosition.y + ground.low + height * motion.airborneHeight[index] - extent().low,
        bindPosition.z);
    });
  } finally {
    joints.forEach((joint, index) => joint.quaternion.copy(bindRotations[index]));
    model.updateMatrixWorld(true);
  }
  tracks.push(new VectorKeyframeTrack(root.uuid + ".position", times, rootPositions.concat(rootPositions.slice(0, 3))));
  return new AnimationClip(motion.version, duration, tracks);
}
