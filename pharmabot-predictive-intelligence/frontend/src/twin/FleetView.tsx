import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { Robot } from "../data/types";
import { worstLevel } from "../lib";
import { levelText } from "../ui";
import { CONTACT, RobotModel, Stage, loadModel, moodOf, webglAvailable } from "./robot";
import { hospitalCorridor } from "./ward";

const BACK_Z = -1.65;

/** The whole fleet in a hospital corridor. The robots look alike; the badge above shows the state. */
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
    stage.scene.background = new THREE.Color("#e9ecea");
    stage.scene.environmentIntensity = 0.7;
    stage.scene.fog = new THREE.Fog("#e9ecea", 11, 24);
    stage.scene.add(hospitalCorridor());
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
      const { clientWidth: w } = host.current!;
      const wide = w > 760;
      const width = front * 1.12 + (wide ? 1.0 : 0.75);
      const half = Math.tan(THREE.MathUtils.degToRad(15)) * stage.camera.aspect;
      const d = Math.max(4.6, width / 2 / half);
      stage.camera.position.set(-0.18 * d, 1.15 + 0.25 * d, 0.98 * d);
      stage.camera.lookAt(0, 0.65, -0.65);
      // leave room for the headline: upper left, or above on phones
      stage.camera.clearViewOffset();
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
        const m = new RobotModel(template);
        m.root.position.copy(spots[i]);
        m.root.rotation.y = -0.25;
        m.root.traverse((o) => {
          if (o instanceof THREE.Mesh && o.name !== "expression" && o.name !== CONTACT) o.castShadow = o.receiveShadow = true;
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

  const click = (e: React.MouseEvent) => {
    const l = live.current;
    if (!l) return;
    const hits = [...l.models].flatMap(([id, m]) => l.stage.pick(e, [m.root]).slice(0, 1).map((hit) => ({ id, distance: hit.distance })));
    const nearest = hits.sort((a, b) => a.distance - b.distance)[0];
    if (nearest) onOpen(nearest.id);
  };
  return (
    <div className="fleet-view" ref={host} onClick={click}>
      <div className="fleet-tags" ref={tags}>
        {robots.map((r) => {
          const mood = moodOf(worstLevel(r), r.in_service);
          return (
            <button key={r.id} className={`tag ${mood}`} hidden={!ready}
              onClick={(e) => { e.stopPropagation(); onOpen(r.id); }}>
              <i className={`dot ${mood}`} />{r.id}<span className="sr"> {levelText(worstLevel(r), r.in_service)}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
