import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import map from "../../../digital-twin/component-map.json";
import glbUrl from "../../../cad-models/pharmabot.glb?url";
import type { Level } from "../data/types";

export const componentMap = map;
export type Mood = "good" | "warning" | "critical" | "repair";
export const LEVEL_COLOR: Record<Mood, string> = {
  good: "#16a34a", warning: "#f59e0b", critical: "#dc2626", repair: "#9ca3af",
};
export const moodOf = (level: Level | undefined, inService = true): Mood =>
  !inService ? "repair" : (level ?? "good");

/** The static demo carries the model inside its code, because some hosts do not serve .glb files. */
async function loadFile() {
  const loader = new GLTFLoader();
  if (import.meta.env.MODE !== "demo") return loader.loadAsync(glbUrl);
  const { default: uri } = await import("../../../cad-models/pharmabot.glb?inline");
  const bytes = Uint8Array.from(atob(uri.slice(uri.indexOf(",") + 1)), (c) => c.charCodeAt(0));
  return loader.parseAsync(bytes.buffer, "");
}

let model: Promise<THREE.Group> | null = null;

/** Loads the GLB once and groups its solids by CAD part ("motor_left-hub" -> "motor_left"). */
export function loadModel(): Promise<THREE.Group> {
  model ??= loadFile().then((gltf) => {
    const root = new THREE.Group();
    const parts = new Map<string, THREE.Group>();
    const meshes: THREE.Mesh[] = [];
    gltf.scene.traverse((o) => { if (o instanceof THREE.Mesh) meshes.push(o); });
    for (const mesh of meshes) {
      const name = mesh.name || mesh.parent?.name || "";
      const [part, solid] = name.split("-");
      let group = parts.get(part);
      if (!group) {
        group = new THREE.Group();
        group.name = part;
        parts.set(part, group);
        root.add(group);
      }
      mesh.name = solid;
      group.add(mesh);
    }
    projectScreenUv(parts.get("screen")!.children[0] as THREE.Mesh);
    return root;
  });
  return model;
}

/** Planar mapping, so the curved screen can show a canvas. */
function projectScreenUv(mesh: THREE.Mesh) {
  const p = mesh.geometry.getAttribute("position");
  const uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) {
    uv[2 * i] = (p.getX(i) + 0.126) / 0.252;
    uv[2 * i + 1] = (p.getY(i) - 0.565) / 0.47;
  }
  mesh.geometry.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
}

function canvasTexture(w: number, h: number) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return { ctx: canvas.getContext("2d")!, texture };
}

const deg = THREE.MathUtils.degToRad;
/** Things that turn: solid name -> part, centre and axis, in the model's own metres. */
const SPINNING = [
  { part: "motor_left", solids: ["tyre", "hub"], centre: [0.178, 0.084, 0], axis: "x" },
  { part: "motor_right", solids: ["tyre", "hub"], centre: [-0.178, 0.084, 0], axis: "x" },
  { part: "fan", solids: ["blades"], centre: [0, 0.455, 0.164], axis: "z" },
] as const;
const WHEEL_RADIUS = 0.084;

let sharedFace: THREE.CanvasTexture | null = null;
let sharedScreen: THREE.CanvasTexture | null = null;

/** The face never changes: a robot's state belongs on its badge, not on its body. */
function neutralFace() {
  if (sharedFace) return sharedFace;
  const { ctx, texture } = canvasTexture(512, 288);
  ctx.strokeStyle = ctx.fillStyle = "#f4f8fa";
  ctx.lineCap = "round";
  ctx.lineWidth = 13;
  for (const x of [140, 372]) {
    ctx.beginPath(); ctx.arc(x, 132, 54, 0, 7); ctx.stroke();
    ctx.beginPath(); ctx.arc(x, 132, 27, 0, 7); ctx.fill();
  }
  ctx.lineWidth = 9;
  ctx.beginPath(); ctx.moveTo(236, 220); ctx.lineTo(276, 220); ctx.stroke();
  ctx.lineWidth = 6;
  for (const [x, d] of [[44, -1], [468, 1]] as const) {
    ctx.beginPath();
    ctx.moveTo(x, 206); ctx.lineTo(x + 26 * d, 200);
    ctx.moveTo(x, 224); ctx.lineTo(x + 26 * d, 228);
    ctx.stroke();
  }
  return (sharedFace = texture);
}

function neutralScreen() {
  if (sharedScreen) return sharedScreen;
  const { ctx, texture } = canvasTexture(256, 480);
  const g = ctx.createLinearGradient(0, 0, 200, 480);
  g.addColorStop(0, "#20262a");
  g.addColorStop(1, "#3a4349");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 256, 480);
  ctx.fillStyle = "rgba(255,255,255,.05)";
  ctx.beginPath(); ctx.moveTo(256, 60); ctx.lineTo(256, 250); ctx.lineTo(60, 480); ctx.lineTo(0, 480);
  ctx.lineTo(0, 360); ctx.fill();
  return (sharedScreen = texture);
}

/** One robot in a scene. All robots look the same. */
export class RobotModel {
  readonly root: THREE.Group;
  readonly parts = new Map<string, THREE.Group>();
  private materials: THREE.Material[] = [];
  private turning: { mesh: THREE.Object3D; centre: THREE.Vector3; axis: "x" | "z" }[] = [];
  private angle = { x: 0, z: 0 };

  constructor(template: THREE.Group) {
    this.root = template.clone(true);
    for (const g of this.root.children) this.parts.set(g.name, g as THREE.Group);
    const led = new THREE.MeshStandardMaterial({ color: "#d9e6ea", emissive: "#dff1f7", emissiveIntensity: 0.75 });
    const glass = new THREE.MeshStandardMaterial({
      color: "#05070a", roughness: 0.15, metalness: 0.1,
      emissive: "#ffffff", emissiveMap: neutralScreen(), emissiveIntensity: 0.9,
    });
    const paint = new THREE.MeshBasicMaterial({ map: neutralFace(), transparent: true, toneMapped: false });
    this.materials.push(led, glass, paint);
    this.root.traverse((o) => { if (o instanceof THREE.Mesh && o.name === "led") o.material = led; });
    (this.parts.get("screen")!.children[0] as THREE.Mesh).material = glass;
    const face = new THREE.Mesh(new THREE.PlaneGeometry(0.29, 0.163), paint);
    face.name = "expression";
    face.position.set(0, 1.1885, 0.2195);
    face.rotation.x = deg(-14);
    this.parts.get("head")!.add(face);
    for (const s of SPINNING)
      for (const mesh of this.parts.get(s.part)!.children)
        if ((s.solids as readonly string[]).includes(mesh.name))
          this.turning.push({ mesh, centre: new THREE.Vector3(...s.centre), axis: s.axis });
  }

  /** Turns wheels by the way driven and the fan by its speed, slowed down so the eye can follow. */
  spin(dt: number, metresPerSecond: number, fanRpm: number) {
    this.angle.x += (metresPerSecond / WHEEL_RADIUS) * dt * 0.35;
    this.angle.z += (fanRpm / 60) * 2 * Math.PI * dt * 0.02;
    for (const t of this.turning) {
      const axis = new THREE.Vector3(t.axis === "x" ? 1 : 0, 0, t.axis === "z" ? 1 : 0);
      t.mesh.quaternion.setFromAxisAngle(axis, this.angle[t.axis]);
      t.mesh.position.copy(t.centre).sub(t.centre.clone().applyQuaternion(t.mesh.quaternion));
    }
  }

  dispose() {
    this.materials.forEach((m) => m.dispose());
  }
}

/** Renderer, camera and lights shared by both views. Draws only when something changed. */
export class Stage {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(30, 1, 0.1, 60);
  onFrame: (dt: number) => boolean = () => false;
  onResize: () => void = () => {};
  private dirty = true;
  private raf = 0;
  private last = performance.now();
  private observer: ResizeObserver;

  constructor(readonly host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.92;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    host.prepend(this.renderer.domElement);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.55;
    pmrem.dispose();
    this.observer = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = host;
      if (!w || !h) return;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.onResize();
      this.camera.updateProjectionMatrix();
      this.dirty = true;
    });
    this.observer.observe(host);
    const loop = (t: number) => {
      this.raf = requestAnimationFrame(loop);
      const dt = Math.min(0.1, (t - this.last) / 1000);
      this.last = t;
      if (this.onFrame(dt) || this.dirty) {
        this.dirty = false;
        this.renderer.render(this.scene, this.camera);
      }
    };
    this.raf = requestAnimationFrame(loop);
  }

  sun(x: number, y: number, z: number, extent: number, intensity = 1.9) {
    const light = new THREE.DirectionalLight("#fffaf2", intensity);
    light.position.set(x, y, z);
    light.castShadow = true;
    light.shadow.mapSize.set(2048, 2048);
    light.shadow.radius = 5;
    light.shadow.normalBias = 0.02;
    Object.assign(light.shadow.camera, {
      left: -extent, right: extent, top: extent, bottom: -extent, near: 0.5, far: 30,
    });
    this.scene.add(light);
  }

  invalidate() { this.dirty = true; }

  /** Position in CSS pixels inside the host. */
  project(v: THREE.Vector3) {
    const p = v.clone().project(this.camera);
    return {
      x: ((p.x + 1) / 2) * this.host.clientWidth, y: ((1 - p.y) / 2) * this.host.clientHeight,
    };
  }

  pick(e: { clientX: number; clientY: number }, targets: THREE.Object3D[]) {
    const r = this.host.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(
      ((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), this.camera);
    return ray.intersectObjects(targets, true);
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}

let supported: boolean | undefined;

/** Checked once: each check costs a context, and browsers drop the oldest after about 16. */
export function webglAvailable(): boolean {
  if (supported === undefined) {
    try {
      const gl = document.createElement("canvas").getContext("webgl2");
      supported = !!gl;
      gl?.getExtension("WEBGL_lose_context")?.loseContext();
    } catch {
      supported = false;
    }
  }
  return supported;
}
