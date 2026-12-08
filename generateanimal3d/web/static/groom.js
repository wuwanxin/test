import * as THREE from 'three';

const vertexShader = `
  attribute vec3 corners;
  attribute vec3 barycentric;
  attribute vec2 rootUv;
  attribute float along;
  uniform highp sampler2D posedVertices;
  uniform int textureWidth;
  varying vec2 vHairUv;
  varying float vAlong;
  varying float vLight;

  vec3 posedVertex(float index) {
    int i = int(index);
    return texelFetch(posedVertices, ivec2(i % textureWidth, i / textureWidth), 0).xyz;
  }

  void main() {
    vec3 a = posedVertex(corners.x);
    vec3 b = posedVertex(corners.y);
    vec3 c = posedVertex(corners.z);
    vec3 edge = b - a;
    vec3 u = edge / max(length(edge), 1e-8);
    vec3 n = cross(edge, c - a);
    n /= max(length(n), 1e-8);
    vec3 v = cross(n, u);
    vec3 root = a * barycentric.x + b * barycentric.y + c * barycentric.z;
    vec3 point = root + u * position.x + v * position.y + n * position.z;
    vec3 worldNormal = normalize(mat3(modelMatrix) * n + vec3(1e-8));
    vLight = 0.70 + 0.55 * max(0.0, dot(worldNormal, normalize(vec3(4.0, 6.0, 3.0))));
    vHairUv = rootUv;
    vAlong = along;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(point, 1.0);
  }
`;

const fragmentShader = `
  uniform sampler2D albedo;
  varying vec2 vHairUv;
  varying float vAlong;
  varying float vLight;

  void main() {
    vec3 base = texture2D(albedo, vHairUv).rgb;
    vec3 color = base * vLight * mix(0.72, 1.5, vAlong) + vec3(0.023) * vAlong;
    gl_FragColor = vec4(color, mix(0.92, 0.37, vAlong));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function readGroom(buffer, body) {
  if (buffer.byteLength < 16) throw new Error("Incomplete groom");
  const header = new DataView(buffer);
  const strands = header.getUint32(4, true);
  const samples = header.getUint32(8, true);
  const faceCount = body.geometry.index?.count / 3;
  if (header.getUint32(0, true) !== 0x31524847 || header.getUint32(12, true) !== faceCount ||
      strands < 1 || strands > 20000 || samples < 2 || samples > 32 ||
      buffer.byteLength !== 16 + strands * (4 + 12 + samples * 12)) {
    throw new Error("Groom does not match the model");
  }
  return {
    strands, samples, faceCount,
    triangles: new Uint32Array(buffer, 16, strands),
    weights: new Float32Array(buffer, 16 + strands * 4, strands * 3),
    offsets: new Float32Array(buffer, 16 + strands * 16, strands * samples * 3),
  };
}

export class Groom {
  constructor(body, buffer) {
    const {strands, samples, faceCount, triangles, weights, offsets} = readGroom(buffer, body);
    if (!body.geometry.attributes.uv || !body.material.map) throw new Error("Missing groom color texture");
    this.body = body;
    this.strands = strands;
    const vertexCount = body.geometry.attributes.position.count;
    const width = Math.ceil(Math.sqrt(vertexCount));
    const height = Math.ceil(vertexCount / width);
    this.data = new Float32Array(width * height * 4);
    this.texture = new THREE.DataTexture(this.data, width, height, THREE.RGBAFormat, THREE.FloatType);
    const count = strands * samples;
    const corners = new Float32Array(count * 3);
    const barycentric = new Float32Array(count * 3);
    const rootUv = new Float32Array(count * 2);
    const along = new Float32Array(count);
    const lines = new Uint32Array(strands * (samples - 1) * 2);
    const used = new Set();
    const uv = body.geometry.attributes.uv;
    for (let strand = 0; strand < strands; strand++) {
      if (triangles[strand] >= faceCount) throw new Error("Groom triangle out of bounds");
      const face = triangles[strand] * 3;
      const ids = [0, 1, 2].map(i => body.geometry.index.getX(face + i));
      const bary = weights.subarray(strand * 3, strand * 3 + 3);
      let x = 0, y = 0;
      for (let i = 0; i < 3; i++) {
        used.add(ids[i]);
        x += uv.getX(ids[i]) * bary[i];
        y += uv.getY(ids[i]) * bary[i];
      }
      for (let point = 0; point < samples; point++) {
        const index = strand * samples + point;
        corners.set(ids, index * 3);
        barycentric.set(bary, index * 3);
        rootUv[index * 2] = x;
        rootUv[index * 2 + 1] = y;
        along[index] = point / (samples - 1);
        if (point < samples - 1) {
          const segment = 2 * (strand * (samples - 1) + point);
          lines[segment] = index;
          lines[segment + 1] = index + 1;
        }
      }
    }
    this.vertices = Uint32Array.from(used);
    this.point = new THREE.Vector3();
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(offsets, 3));
    geometry.setAttribute("corners", new THREE.BufferAttribute(corners, 3));
    geometry.setAttribute("barycentric", new THREE.BufferAttribute(barycentric, 3));
    geometry.setAttribute("rootUv", new THREE.BufferAttribute(rootUv, 2));
    geometry.setAttribute("along", new THREE.BufferAttribute(along, 1));
    geometry.setIndex(new THREE.BufferAttribute(lines, 1));
    const material = new THREE.ShaderMaterial({
      vertexShader, fragmentShader, transparent: true, depthWrite: false,
      uniforms: {
        posedVertices: {value: this.texture}, textureWidth: {value: width},
        albedo: {value: body.material.map}
      }
    });
    this.lines = new THREE.LineSegments(geometry, material);
    this.lines.frustumCulled = false;
    body.add(this.lines);
    this.update();
  }

  update() {
    this.body.updateWorldMatrix(true, false);
    const positions = this.body.geometry.attributes.position;
    for (const index of this.vertices) {
      this.point.fromBufferAttribute(positions, index);
      this.body.applyBoneTransform(index, this.point);
      this.point.toArray(this.data, index * 4);
    }
    this.texture.needsUpdate = true;
  }

  dispose() {
    this.lines.removeFromParent();
    this.lines.geometry.dispose();
    this.lines.material.dispose();
    this.texture.dispose();
  }
}
