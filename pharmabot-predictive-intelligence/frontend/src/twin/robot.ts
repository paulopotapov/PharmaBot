import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import map from "../../../digital-twin/component-map.json";
import glbUrl from "../../../cad-models/pharmabot.glb?url";
import type { Level } from "../data/types";
import { Occlusion } from "./occlusion";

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

/** Surface finish by CAD material name. A clear coat gives paint and glass a second, sharper reflection. */
const FINISH: Record<string, THREE.MeshPhysicalMaterialParameters> = {
  shell: { color: "#f3f4f5", roughness: 0.4, clearcoat: 0.7, clearcoatRoughness: 0.14 },
  black: { color: "#15181b", roughness: 0.42, clearcoat: 0.8, clearcoatRoughness: 0.2 },
  glass: { color: "#05070a", roughness: 0.1, clearcoat: 1, clearcoatRoughness: 0.03 },
  grey: { color: "#7d858b", roughness: 0.34, metalness: 0.75 },
  metal: { color: "#c3c8cd", roughness: 0.24, metalness: 1 },
  copper: { color: "#c26d38", roughness: 0.28, metalness: 1 },
  battery: { color: "#8d959c", roughness: 0.45, metalness: 0.4, clearcoat: 0.3, clearcoatRoughness: 0.3 },
  rubber: { color: "#121315", roughness: 0.92, sheen: 0.4, sheenRoughness: 0.6, sheenColor: "#5a6066" },
};

function finish(source: THREE.MeshStandardMaterial) {
  const look = FINISH[source.name];
  if (!look) return source;
  const m = new THREE.MeshPhysicalMaterial(look);
  m.name = source.name;
  return m;
}

let model: Promise<THREE.Group> | null = null;

/** Loads the GLB once and groups its solids by CAD part ("motor_left-hub" -> "motor_left"). */
export function loadModel(): Promise<THREE.Group> {
  model ??= loadFile().then((gltf) => {
    const root = new THREE.Group();
    const parts = new Map<string, THREE.Group>();
    const meshes: THREE.Mesh[] = [];
    gltf.scene.traverse((o) => { if (o instanceof THREE.Mesh) meshes.push(o); });
    const finished = new Map<THREE.Material, THREE.Material>();
    for (const mesh of meshes) {
      const source = mesh.material as THREE.MeshStandardMaterial;
      if (!finished.has(source)) finished.set(source, finish(source));
      mesh.material = finished.get(source)!;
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
/** Name of the mesh that is painted on the floor and must not cast a shadow itself. */
export const CONTACT = "contact";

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

let sharedContact: THREE.Mesh | null = null;

/** The soft dark patch that light from all sides leaves under the base. */
function contactShadow() {
  if (!sharedContact) {
    const { ctx, texture } = canvasTexture(256, 256);
    ctx.filter = "blur(20px)";
    ctx.beginPath(); ctx.roundRect(56, 48, 144, 160, 34); ctx.fill();
    sharedContact = new THREE.Mesh(
      new THREE.PlaneGeometry(0.8, 0.8),
      new THREE.MeshBasicMaterial({ map: texture, color: "#000000", transparent: true, opacity: 0.5, depthWrite: false }),
    );
    sharedContact.name = CONTACT;
    sharedContact.rotation.x = -Math.PI / 2;
    sharedContact.position.y = 0.003;
  }
  return sharedContact.clone();
}

/**
 * A photo studio as the light source of all reflections: large soft boxes in a dim room, so that
 * curved white panels show a gradient instead of one flat tone.
 */
function studio() {
  const scene = new THREE.Scene();
  const room = new THREE.Mesh(new THREE.BoxGeometry(12, 7, 12),
    new THREE.MeshBasicMaterial({ color: "#6c7278", side: THREE.BackSide }));
  room.position.y = 3;
  scene.add(room);
  const panel = (w: number, h: number, at: [number, number, number], power: number, tint = "#ffffff") => {
    const m = new THREE.MeshBasicMaterial({ color: new THREE.Color(tint).multiplyScalar(power) });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), m);
    mesh.position.set(...at);
    mesh.lookAt(0, 0.7, 0);
    scene.add(mesh);
  };
  panel(5, 5, [0, 6.2, 0.5], 3.2); // overhead
  panel(2.2, 5, [-5, 2.6, 3], 5, "#fff6ea"); // key side, tall strip
  panel(1.1, 5, [5.2, 2.4, 1.5], 3.4, "#e6f1ff"); // fill side, narrow strip
  panel(0.9, 5.5, [3.3, 0.4, 4.9], 1.7, "#f2f8ff"); // the streak on the screen
  panel(5, 1.6, [0, 3.2, -5.4], 3, "#e6f1ff"); // rim from behind
  return scene;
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
    const led = new THREE.MeshStandardMaterial({ color: "#d9e6ea", emissive: "#dff1f7", emissiveIntensity: 1.1 });
    const glass = new THREE.MeshPhysicalMaterial({
      ...FINISH.glass, emissive: "#ffffff", emissiveMap: neutralScreen(), emissiveIntensity: 0.55,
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
    this.root.add(contactShadow());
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
  private occlusion: Occlusion;
  private slowFrames = 0;
  private tooSlow = false;

  constructor(readonly host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.VSMShadowMap;
    host.prepend(this.renderer.domElement);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(studio(), 0.02).texture;
    this.scene.environmentIntensity = 0.85;
    pmrem.dispose();
    // darkens the gaps where parts meet: shelves, wheels, the joint of head and body
    this.occlusion = new Occlusion(this.renderer);
    this.observer = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = host;
      if (!w || !h) return;
      this.renderer.setSize(w, h, false);
      this.occlusion.setSize(this.renderer.domElement.width, this.renderer.domElement.height);
      this.camera.aspect = w / h;
      this.onResize();
      this.camera.updateProjectionMatrix();
      this.dirty = true;
    });
    this.observer.observe(host);
    const loop = (t: number) => {
      this.raf = requestAnimationFrame(loop);
      const gap = t - this.last;
      const dt = Math.min(0.1, gap / 1000);
      this.last = t;
      if (this.onFrame(dt) || this.dirty) {
        this.dirty = false;
        this.occlusion.render(this.scene, this.camera);
        // a weak graphics chip gets a smooth picture before a detailed one
        this.slowFrames = gap > 45 && gap < 1000 ? this.slowFrames + 1 : Math.max(0, this.slowFrames - 1);
        if (this.slowFrames > 24) this.tooSlow = true;
        if (this.tooSlow) this.occlusion.strength = 0;
      }
    };
    this.raf = requestAnimationFrame(loop);
  }

  /** Main light with soft shadows, and a cool light from behind that draws the outline. */
  sun(x: number, y: number, z: number, extent: number, intensity = 2.7) {
    const light = new THREE.DirectionalLight("#fff8ef", intensity);
    light.position.set(x, y, z);
    light.castShadow = true;
    light.shadow.mapSize.set(4096, 4096);
    light.shadow.radius = 6;
    light.shadow.blurSamples = 16;
    light.shadow.normalBias = 0.015;
    light.shadow.bias = -0.0002;
    Object.assign(light.shadow.camera, {
      left: -extent, right: extent, top: extent, bottom: -extent, near: 0.5, far: 30,
    });
    const rim = new THREE.DirectionalLight("#dbe9ff", intensity * 0.45);
    rim.position.set(-x, y * 0.8, -z);
    this.scene.add(light, rim);
  }

  /** 1 is full strength. A see-through shell must not darken what lies behind it. */
  occlude(strength: number) { if (!this.tooSlow) this.occlusion.strength = strength; }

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
    this.occlusion.dispose();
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
