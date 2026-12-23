import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { Robot } from "../data/types";
import { worstLevel } from "../lib";
import { RobotModel, Stage, loadModel, moodOf, webglAvailable } from "./robot";

const BACK_Z = -1.35;

/** The whole fleet on the shop floor. Shelf lights and faces show each robot's state. */
export function FleetView({ robots, onOpen }: { robots: Robot[]; onOpen: (id: string) => void }) {
  const host = useRef<HTMLDivElement>(null);
  const tags = useRef<HTMLDivElement>(null);
  const live = useRef<{ stage: Stage; models: Map<string, RobotModel> } | null>(null);
  const [ready, setReady] = useState(false);
  const ids = robots.map((r) => r.id).join();

  useEffect(() => {
    if (!webglAvailable() || !ids) return;
    const stage = new Stage(host.current!);
    const names = ids.split(",");
    const models = new Map<string, RobotModel>();
    let gone = false;
    stage.scene.background = new THREE.Color("#dfe6e6");
    stage.scene.fog = new THREE.Fog("#dfe6e6", 9, 20);
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(60, 40),
      new THREE.MeshStandardMaterial({ color: "#2f8a78", roughness: 0.42, metalness: 0.05 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    const line = new THREE.Mesh(
      new THREE.PlaneGeometry(60, 0.07),
      new THREE.MeshStandardMaterial({ color: "#e8c547", roughness: 0.6 }),
    );
    line.rotation.x = -Math.PI / 2;
    line.position.set(0, 0.002, 1.05);
    stage.scene.add(floor, line);
    stage.sun(-3, 7, 5, 6);

    const front = Math.ceil(names.length / 2);
    const spots = names.map((_, i) => {
      const back = i >= front;
      const n = back ? names.length - front : front;
      const k = back ? i - front : i;
      return new THREE.Vector3((k - (n - 1) / 2) * 1.12, 0, back ? BACK_Z : 0);
    });
    stage.onResize = () => {
      // keep the row in frame on narrow screens
      const { clientWidth: w, clientHeight: h } = host.current!;
      const wide = w > 760;
      const width = front * 1.12 + (wide ? 2.5 : 0.75);
      const half = Math.tan(THREE.MathUtils.degToRad(15)) * stage.camera.aspect;
      const d = Math.max(4.6, width / 2 / half);
      stage.camera.position.set(-0.35 * d, 1.05 + 0.13 * d, 0.93 * d);
      stage.camera.lookAt(0, 0.66, -0.4);
      // leave room for the headline: upper left, or above on phones
      stage.camera.setViewOffset(w, h, wide ? -0.15 * w : 0.04 * w, wide ? -0.03 * h : -0.14 * h, w, h);
      stagger();
    };
    /** Puts each robot of the back row on the floor where the camera sees a gap in the front row. */
    const stagger = () => {
      stage.camera.updateProjectionMatrix();
      stage.camera.updateMatrixWorld();
      for (let i = front; i < names.length; i++) {
        const gap = new THREE.Vector3(spots[i - front].x + 0.56, 0.9, 0);
        const ray = gap.clone().sub(stage.camera.position);
        spots[i].x = gap.x + (ray.x * BACK_Z) / ray.z;
        models.get(names[i])?.root.position.copy(spots[i]);
      }
    };
    const place = () => {
      stage.camera.updateMatrixWorld();
      names.forEach((_, i) => {
        const tag = tags.current?.children[i] as HTMLElement | undefined;
        const p = stage.project(spots[i].clone().add(new THREE.Vector3(0, 1.4, 0)));
        if (tag) tag.style.transform = `translate(-50%, -100%) translate(${p.x}px, ${p.y}px)`;
      });
    };
    loadModel().then((template) => {
      if (gone) return;
      names.forEach((id, i) => {
        const m = new RobotModel(template, id);
        m.root.position.copy(spots[i]);
        m.root.rotation.y = -0.42;
        m.root.traverse((o) => {
          if (o instanceof THREE.Mesh && o.name !== "expression") o.castShadow = o.receiveShadow = true;
        });
        stage.scene.add(m.root);
        models.set(id, m);
      });
      stage.invalidate();
      setReady(true);
    });
    stage.onFrame = () => { place(); return false; };
    live.current = { stage, models };
    return () => {
      gone = true;
      live.current = null;
      models.forEach((m) => m.dispose());
      stage.dispose();
      setReady(false);
    };
  }, [ids]);

  useEffect(() => {
    for (const r of robots) {
      const changed = live.current?.models.get(r.id)
        ?.setStatus(moodOf(worstLevel(r), r.in_service), r.battery_soc);
      if (changed) live.current!.stage.invalidate();
    }
  }, [robots, ready]);

  const click = (e: React.MouseEvent) => {
    const l = live.current;
    if (!l) return;
    for (const [id, m] of l.models) if (l.stage.pick(e, [m.root]).length) return onOpen(id);
  };
  return (
    <div className="fleet-view" ref={host} onClick={click}>
      <div className="fleet-tags" ref={tags}>
        {robots.map((r) => {
          const mood = moodOf(worstLevel(r), r.in_service);
          return (
            <button key={r.id} className={`tag ${mood}`} hidden={!ready}
              onClick={(e) => { e.stopPropagation(); onOpen(r.id); }}>
              {r.id}
            </button>
          );
        })}
      </div>
    </div>
  );
}
