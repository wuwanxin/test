import * as THREE from 'three';
import { OrbitControls } from '/vendor/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from '/vendor/examples/jsm/loaders/GLTFLoader.js';
import { Groom } from './groom.js';
import { createRunClip } from './preset-motion.js';

export class ModelViewer {
  constructor(element) {
    this.element = element;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, .01, 100);
    this.renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.25;
    this.element.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.needsRender = true;
    this.controls.addEventListener("change", () => { this.needsRender = true; });
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x6e7e8c, 2.2));
    const key = new THREE.DirectionalLight(0xffebd9, 2.8);
    key.position.set(4, 6, 3);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0xb7e6ff, 1.7);
    rim.position.set(-4, 3, -4);
    this.scene.add(rim);
    this.grid = new THREE.GridHelper(24, 48, 0x476969, 0x2f4549);
    this.scene.add(this.grid);
    this.loader = new GLTFLoader();
    this.clock = new THREE.Clock();
    this.request = 0;
    this.resize = new ResizeObserver(() => this.resizeFrame());
    this.resize.observe(element);
    this.renderer.setAnimationLoop(() => {
      const delta = Math.min(this.clock.getDelta(), .05);
      if (this.element.hidden) return;
      if (this.playing) {
        this.mixer.update(delta);
        if (this.groom?.lines.visible) this.updateGroom();
      }
      this.controls.update();
      if (this.playing || this.needsRender) {
        this.renderer.render(this.scene, this.camera);
        this.needsRender = false;
      }
    });
  }

  resizeFrame() {
    const {width, height} = this.element.getBoundingClientRect();
    if (!width || !height) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.needsRender = true;
  }

  async load(url) {
    const request = ++this.request;
    this.clearScene();
    const gltf = await this.loader.loadAsync(url);
    if (request !== this.request) {
      this.disposeObject(gltf.scene);
      return null;
    }
    this.object = gltf.scene;
    this.profile = gltf.parser.json.extras?.skeletonProfile;
    this.body = null;
    this.object.traverse(node => {
      if (node.isSkinnedMesh && !this.body) this.body = node;
    });
    this.scene.add(this.object);
    const box = new THREE.Box3().setFromObject(this.object);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    this.frame = {center, length: Math.max(size.x, size.y, size.z, .1)};
    this.grid.position.set(center.x, box.min.y - this.frame.length * .015, center.z);
    this.grid.scale.setScalar(this.frame.length / 8);
    this.skeleton = new THREE.SkeletonHelper(this.object);
    this.skeleton.material.depthTest = false;
    this.skeleton.renderOrder = 2;
    this.skeleton.visible = false;
    this.hasSkeleton = this.skeleton.bones.length > 0;
    this.scene.add(this.skeleton);
    this.mixer = new THREE.AnimationMixer(this.object);
    this.action = gltf.animations.length ? this.mixer.clipAction(gltf.animations[0]) : null;
    this.reset();
    return {animated: Boolean(this.action), skeleton: this.hasSkeleton};
  }

  disposeObject(object) {
    const geometries = new Set(), materials = new Set(), textures = new Set();
    object.traverse(node => {
      if (node.geometry) geometries.add(node.geometry);
      for (const material of [node.material].flat().filter(Boolean)) {
        materials.add(material);
        for (const property of Object.values(material)) if (property?.isTexture) textures.add(property);
      }
    });
    geometries.forEach(value => value.dispose());
    materials.forEach(value => value.dispose());
    textures.forEach(value => value.dispose());
  }

  clearScene() {
    this.playing = false;
    if (!this.object) return;
    this.groom?.dispose();
    this.groom = null;
    this.mixer.stopAllAction();
    this.mixer.uncacheRoot(this.object);
    this.scene.remove(this.object, this.skeleton);
    this.disposeObject(this.object);
    this.disposeObject(this.skeleton);
    this.object = null;
    this.body = null;
    this.action = null;
    this.frame = null;
  }

  reset() {
    if (!this.frame) return;
    const {center, length} = this.frame;
    this.controls.target.copy(center);
    const aspect = Math.max(this.camera.aspect, .5);
    const distance = length * 1.9 / Math.min(1, aspect);
    this.camera.position.copy(center).add(new THREE.Vector3(1, .34, .82).normalize().multiplyScalar(distance));
    this.camera.near = length / 150;
    this.camera.far = length * 100;
    this.camera.updateProjectionMatrix();
    this.controls.maxDistance = length * 12;
    this.controls.update();
    this.needsRender = true;
  }

  showSkeleton(visible) {
    if (this.skeleton) this.skeleton.visible = visible && this.hasSkeleton;
    this.needsRender = true;
  }

  async loadGroom(url, visible) {
    const request = this.request;
    if (!this.body) return false;
    const response = await fetch(url);
    if (!response.ok) throw new Error("Unable to load web groom");
    const data = await response.arrayBuffer();
    if (request !== this.request) return false;
    this.scene.updateMatrixWorld(true);
    this.groom = new Groom(this.body, data);
    this.groom.lines.visible = visible;
    this.needsRender = true;
    return true;
  }

  updateGroom() {
    this.scene.updateMatrixWorld(true);
    this.groom.update();
  }

  showGroom(visible) {
    if (!this.groom) return;
    this.groom.lines.visible = visible;
    if (visible) this.updateGroom();
    this.needsRender = true;
  }

  togglePlayback() {
    if (!this.action) return false;
    this.playing = !this.playing;
    if (this.playing) this.action.play();
    return this.playing;
  }

  async loadRunPreset(url) {
    const request = this.request;
    const response = await fetch(url);
    if (!response.ok) throw new Error("Unable to load the run preset");
    const motion = await response.json();
    if (request !== this.request) return false;
    const clip = createRunClip(this.body, this.object, this.profile, motion);
    this.action = this.mixer.clipAction(clip);
    return true;
  }

  restoreStance() {
    this.playing = false;
    this.action?.stop();
    if (this.groom?.lines.visible) this.updateGroom();
    this.needsRender = true;
  }
}
