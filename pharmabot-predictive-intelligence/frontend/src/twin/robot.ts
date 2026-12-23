import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import map from "../../../digital-twin/component-map.json";
import glbUrl from "../../../cad-models/pharmabot.glb?url";
import type { Level } from "../data/types";

export const componentMap = map;
export type Mood = "good" | "warning" | "critical" | "repair";
export const LEVEL_COLOR: Record<Mood, string> = {
  good: "#19c3ea", warning: "#f2a600", critical: "#e5383b", repair: "#8a96a0",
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

/** One robot in a scene: own LED, face and screen, shared geometry. */
export class RobotModel {
  readonly root: THREE.Group;
  readonly parts = new Map<string, THREE.Group>();
  private led = new THREE.MeshStandardMaterial({ color: "#062a33", emissiveIntensity: 1.6 });
  private face = canvasTexture(512, 288);
  private screen = canvasTexture(256, 480);
  private shown = "";

  constructor(template: THREE.Group, readonly id: string) {
    this.root = template.clone(true);
    for (const g of this.root.children) this.parts.set(g.name, g as THREE.Group);
    this.root.traverse((o) => {
      if (o instanceof THREE.Mesh && o.name === "led") o.material = this.led;
    });
    const glass = this.parts.get("screen")!.children[0] as THREE.Mesh;
    glass.material = new THREE.MeshStandardMaterial({
      color: "#05070a", roughness: 0.15, metalness: 0.1,
      emissive: "#ffffff", emissiveMap: this.screen.texture, emissiveIntensity: 0.95,
    });
    const face = new THREE.Mesh(
      new THREE.PlaneGeometry(0.29, 0.163),
      new THREE.MeshBasicMaterial({ map: this.face.texture, transparent: true, toneMapped: false }),
    );
    face.name = "expression";
    face.position.set(0, 1.1885, 0.2195);
    face.rotation.x = THREE.MathUtils.degToRad(-14);
    this.parts.get("head")!.add(face);
    this.setStatus("good", 100);
  }

  /** Returns true when something visible changed. */
  setStatus(mood: Mood, soc: number): boolean {
    const key = `${mood}${Math.round(soc)}`;
    if (key === this.shown) return false;
    this.shown = key;
    this.led.emissive.set(LEVEL_COLOR[mood]);
    this.drawFace(mood);
    this.drawScreen(mood, soc);
    return true;
  }

  private drawFace(mood: Mood) {
    const { ctx, texture } = this.face;
    ctx.clearRect(0, 0, 512, 288);
    ctx.strokeStyle = ctx.fillStyle = "#f4f8fa";
    ctx.lineCap = "round";
    ctx.lineWidth = 13;
    for (const x of [140, 372]) {
      ctx.beginPath();
      if (mood === "repair") {
        ctx.moveTo(x - 48, 132); ctx.lineTo(x + 48, 132); ctx.stroke();
      } else if (mood === "critical") {
        ctx.moveTo(x - 36, 96); ctx.lineTo(x + 36, 168);
        ctx.moveTo(x + 36, 96); ctx.lineTo(x - 36, 168); ctx.stroke();
      } else {
        ctx.arc(x, 132, 54, 0, 7); ctx.stroke();
        ctx.beginPath();
        ctx.arc(x + (mood === "warning" ? 0 : 6), mood === "warning" ? 150 : 126, 27, 0, 7);
        ctx.fill();
      }
    }
    // mouth and whiskers
    ctx.lineWidth = 9;
    ctx.beginPath();
    if (mood === "good") {
      ctx.arc(240, 212, 16, 0.1, Math.PI); ctx.moveTo(288, 212); ctx.arc(272, 212, 16, 0, Math.PI - 0.1);
    } else {
      ctx.moveTo(232, 222); ctx.lineTo(280, 222);
    }
    ctx.stroke();
    ctx.lineWidth = 6;
    for (const [x, d] of [[44, -1], [468, 1]] as const) {
      ctx.beginPath();
      ctx.moveTo(x, 206); ctx.lineTo(x + 26 * d, 200);
      ctx.moveTo(x, 224); ctx.lineTo(x + 26 * d, 228);
      ctx.stroke();
    }
    texture.needsUpdate = true;
  }

  private drawScreen(mood: Mood, soc: number) {
    const { ctx, texture } = this.screen;
    const g = ctx.createLinearGradient(0, 0, 200, 480);
    const top = { good: "#0b6fb8", warning: "#a86400", critical: "#a51d20", repair: "#4a545c" }[mood];
    const end = { good: "#27b9e8", warning: "#f0ac2e", critical: "#ec5b55", repair: "#87939c" }[mood];
    g.addColorStop(0, top);
    g.addColorStop(1, end);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 256, 480);
    ctx.fillStyle = "rgba(255,255,255,.14)";
    ctx.beginPath(); ctx.moveTo(256, 60); ctx.lineTo(256, 250); ctx.lineTo(60, 480); ctx.lineTo(0, 480);
    ctx.lineTo(0, 360); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.textAlign = "center";
    ctx.font = "600 46px Geist Variable, sans-serif";
    ctx.fillText(this.id, 128, 208);
    ctx.font = "500 23px Geist Variable, sans-serif";
    ctx.fillText({ good: "Ready", warning: "Service soon", critical: "Service now", repair: "In repair" }[mood], 128, 246);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 4;
    ctx.strokeRect(78, 384, 92, 40);
    ctx.fillRect(173, 395, 6, 18);
    ctx.fillRect(85, 391, 78 * Math.min(1, soc / 100), 26);
    texture.needsUpdate = true;
  }

  dispose() {
    this.led.dispose();
    this.face.texture.dispose();
    this.screen.texture.dispose();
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
