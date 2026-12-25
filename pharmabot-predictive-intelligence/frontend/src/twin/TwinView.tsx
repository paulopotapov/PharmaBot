import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { Component, Robot } from "../data/types";
import { hours } from "../lib";
import { CONTACT, LEVEL_COLOR, RobotModel, Stage, componentMap, loadModel, moodOf, webglAvailable } from "./robot";

type Offsets = Record<string, THREE.Vector3>;
const componentOfPart = new Map<string, string>();
const offsets: Offsets = {};
for (const [key, c] of Object.entries(componentMap.components))
  for (const part of c.parts) {
    componentOfPart.set(part, key);
    offsets[part] = new THREE.Vector3(...(c.explode as [number, number, number]));
  }
for (const [part, s] of Object.entries(componentMap.structure))
  offsets[part] = new THREE.Vector3(...(s.explode as [number, number, number]));

interface Props {
  robot: Robot; components: Component[]; selected: string | null; onSelect: (key: string | null) => void;
  seeThrough: boolean; explode: number; /** Wheels and fan follow the telemetry. */ motion: boolean; fanRpm: number; presentation?: boolean; resetKey?: number;
}

export function TwinView({ robot, components, selected, onSelect, seeThrough, explode, motion, fanRpm, presentation = false, resetKey = 0 }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const labels = useRef<HTMLDivElement>(null);
  const lines = useRef<SVGSVGElement>(null);
  const state = useRef({ seeThrough, explode, selected, motion, fanRpm });
  state.current = { seeThrough, explode, selected, motion, fanRpm };
  const live = useRef<{
    stage: Stage; model: RobotModel | null; paint: () => void;
  } | null>(null);
  const robotRef = useRef(robot);
  robotRef.current = robot;
  const [ready, setReady] = useState(false);
  const supported = webglAvailable();

  useEffect(() => {
    if (!supported) return;
    const stage = new Stage(host.current!);
    const { scene, camera, renderer } = stage;
    scene.background = new THREE.Color("#f2f2f0");
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(6, 64),
      new THREE.ShadowMaterial({ opacity: 0.34 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.62, 0.632, 96),
      new THREE.MeshBasicMaterial({ color: "#a7a7a4" }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.001;
    scene.add(floor, ring);
    stage.sun(-2.5, 4.5, 3.5, 1.8);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enablePan = true;
    controls.minDistance = 1.2;
    controls.maxDistance = 7;
    controls.maxPolarAngle = 1.62;
    controls.target.set(0, 0.62, 0);
    let framed = false;
    stage.onResize = () => {
      if (framed) return;
      framed = true;
      const d = Math.max(presentation ? 2.85 : 3.5, 2.3 / camera.aspect + 1.6);
      camera.position.set(-0.55 * d, 0.62 + 0.20 * d, 0.83 * d);
      controls.update();
    };
    controls.addEventListener("change", () => stage.invalidate());

    let model: RobotModel | null = null;
    let gone = false;
    const own = new Map<THREE.Mesh, THREE.MeshStandardMaterial>();
    let shownExplode = 0;
    let shownGlass = 0;

    /** Colours follow the data; opacity follows the see-through mode. */
    const paint = () => {
      if (!model) return;
      const r = robotRef.current;
      const { selected: sel } = state.current;
      for (const [mesh, material] of own) {
        const part = mesh.parent!.name;
        const key = componentOfPart.get(part);
        if (!key) continue;
        const mood = moodOf(r.components[key]?.level);
        const strong = key === sel;
        material.emissive.set(presentation ? "#000000" : LEVEL_COLOR[mood]);
        material.emissiveIntensity = presentation ? 0 : strong ? 0.6 : mood === "critical" ? 0.55 : mood === "warning" ? 0.4 : 0.12;
      }
      stage.invalidate();
    };

    loadModel().then((template) => {
      if (gone) return;
      model = new RobotModel(template);
      model.root.traverse((o) => {
        if (!(o instanceof THREE.Mesh)) return;
        if (o.name === "expression" || o.name === CONTACT) return;
        o.castShadow = o.receiveShadow = true;
        if (o.name === "led") return;
        const m = (o.material as THREE.MeshStandardMaterial).clone();
        o.material = m;
        own.set(o, m);
      });
      scene.add(model.root);
      live.current!.model = model;
      paint();
      setReady(true);
    });

    const anchor = new THREE.Vector3();
    const layoutLabels = () => {
      const box = labels.current;
      if (!box || !model || presentation) return;
      const w = host.current!.clientWidth;
      const h = host.current!.clientHeight;
      const items = [...box.children].map((el) => {
        const key = (el as HTMLElement).dataset.key!;
        const c = componentMap.components[key as keyof typeof componentMap.components];
        anchor.set(...(c.anchor as [number, number, number]))
          .addScaledVector(offsets[c.parts[0]], shownExplode);
        return { el: el as HTMLElement, key, p: stage.project(anchor) };
      });
      // labels sit in two columns beside the robot, ordered by height so leaders never cross
      const centre = stage.project(new THREE.Vector3(0, 0.6, 0)).x;
      const narrow = w < 560;
      const reach = narrow ? w / 2 - 8 : Math.min(w / 2 - 16, 330);
      const left = items.filter((i) => i.p.x < centre).sort((a, b) => a.p.x - b.p.x);
      const right = items.filter((i) => i.p.x >= centre).sort((a, b) => b.p.x - a.p.x);
      while (left.length > 4) right.push(left.pop()!);
      while (right.length > 4) left.push(right.pop()!);
      let svg = "";
      for (const [side, list] of [[-1, left], [1, right]] as const) {
        list.sort((a, b) => a.p.y - b.p.y);
        const gap = h < 520 ? 50 : 58;
        const middle = list.reduce((s, i) => s + i.p.y, 0) / (list.length || 1);
        let y = Math.min(Math.max(70, middle - (gap * (list.length - 1)) / 2), h - 40 - gap * (list.length - 1));
        for (const i of list) {
          const x = Math.min(Math.max(centre + side * reach, 8), w - 8);
          i.el.style.transform = `translate(${x}px, ${y}px) translate(${side < 0 ? "0" : "-100%"}, -50%)`;
          const edge = x - side * (i.el.offsetWidth + 4);
          svg += `<path d="M${edge} ${y}L${edge - side * 22} ${y}L${i.p.x} ${i.p.y}"/><circle cx="${i.p.x}" cy="${i.p.y}" r="3.5"/>`;
          y += gap;
        }
      }
      lines.current!.innerHTML = svg;
    };

    stage.onFrame = (dt) => {
      controls.update();
      const s = state.current;
      const ease = 1 - Math.exp(-dt * 9);
      const glassGoal = s.seeThrough ? 1 : 0;
      const moving = Math.abs(shownExplode - s.explode) > 0.002 || Math.abs(shownGlass - glassGoal) > 0.004;
      if (moving && model) {
        shownExplode += (s.explode - shownExplode) * ease;
        shownGlass += (glassGoal - shownGlass) * ease;
        if (Math.abs(shownExplode - s.explode) < 0.003) shownExplode = s.explode;
        if (Math.abs(shownGlass - glassGoal) < 0.005) shownGlass = glassGoal;
        for (const [name, part] of model.parts) part.position.copy(offsets[name]).multiplyScalar(shownExplode);
        // step back, so the lifted head stays in view
        camera.zoom = 1 - 0.24 * shownExplode;
        camera.updateProjectionMatrix();
        for (const [mesh, material] of own) {
          if (!componentMap.see_through.includes(mesh.parent!.name)) continue;
          const opacity = 1 - 0.86 * shownGlass;
          material.transparent = shownGlass > 0;
          material.opacity = opacity;
          material.depthWrite = shownGlass < 0.5;
          mesh.castShadow = shownGlass < 0.5;
          material.needsUpdate = true;
        }
        stage.occlude(1 - shownGlass);
        stage.invalidate();
      }
      const speed = robotRef.current.in_service ? (robotRef.current.speed_mps ?? 0) : 0;
      const turning = s.motion && model !== null && (speed > 0 || s.fanRpm > 0);
      if (turning) model!.spin(dt, speed, s.fanRpm);
      layoutLabels();
      return moving || turning;
    };

    // a click that did not drag selects the part under the pointer
    let down = { x: 0, y: 0 };
    const el = renderer.domElement;
    el.addEventListener("pointerdown", (e) => { down = { x: e.clientX, y: e.clientY }; });
    el.addEventListener("pointerup", (e) => {
      if (!model || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
      const hits = stage.pick(e, [model.root]).map((x) => x.object.parent!.name)
        .filter((n) => !(state.current.seeThrough && componentMap.see_through.includes(n)));
      onSelect(componentOfPart.get(hits[0] ?? "") ?? null);
    });

    live.current = { stage, model: null, paint };
    return () => {
      gone = true;
      live.current = null;
      controls.dispose();
      model?.dispose();
      own.forEach((m) => m.dispose());
      stage.dispose();
      setReady(false);
    };
    // the scene is rebuilt per robot; everything else flows in through refs
  }, [robot.id, supported, presentation, resetKey]);

  useEffect(() => live.current?.paint(), [robot, selected, ready, motion]);

  return (
    <div className="twin-view" ref={host}>
      {!supported && <p className="empty">This browser cannot draw 3D (WebGL 2 is off). The component list shows the same data.</p>}
      <svg className="leaders" ref={lines} aria-hidden="true" />
      <div className="callouts" ref={labels}>
        {supported && !presentation && components.map((c) => {
          const s = robot.components[c.key];
          return (
            <button key={c.key} data-key={c.key} aria-pressed={selected === c.key} hidden={!ready}
              className={`callout ${moodOf(s?.level)}`} onClick={() => onSelect(selected === c.key ? null : c.key)}>
              <b><i className={`dot ${moodOf(s?.level)}`} />{c.label}</b>
              <span>{s ? hours(s.rul_h) : "No estimate yet"}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
