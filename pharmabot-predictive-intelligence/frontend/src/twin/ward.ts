import * as THREE from "three";

const flat = (color: string, roughness = 0.8) => new THREE.MeshStandardMaterial({ color, roughness });

/** A plain hospital corridor in neutral colours, so that only the badges carry a status. */
export function hospitalCorridor(): THREE.Group {
  const g = new THREE.Group();
  const box = (w: number, h: number, d: number, x: number, y: number, z: number, m: THREE.Material) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m);
    mesh.position.set(x, y, z);
    mesh.receiveShadow = true;
    g.add(mesh);
    return mesh;
  };
  const back = -3;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 16), flat("#aeb0ac", 0.34));
  floor.rotation.x = -Math.PI / 2;
  floor.position.z = 4;
  floor.receiveShadow = true;
  g.add(floor);
  const seam = flat("#969a97", 0.5);
  for (const z of [0.95, -2.2]) {
    const line = new THREE.Mesh(new THREE.PlaneGeometry(40, 0.05), seam);
    line.rotation.x = -Math.PI / 2;
    line.position.set(0, 0.002, z);
    g.add(line);
  }
  const wall = flat("#eef0ee");
  const panel = flat("#dde2e0");
  const rail = flat("#a9a294", 0.5);
  const metal = flat("#b4bbbd", 0.35);
  const door = flat("#e3ddd1", 0.6);
  const glass = new THREE.MeshStandardMaterial({ color: "#b9c8cd", roughness: 0.1, metalness: 0.2 });
  const light = new THREE.MeshBasicMaterial({ color: "#ffffff" });
  box(40, 3.2, 0.1, 0, 1.6, back - 0.05, wall);
  box(40, 0.95, 0.03, 0, 0.475, back + 0.015, panel);
  box(40, 0.1, 0.02, 0, 0.05, back + 0.035, metal);
  for (const x of [-7.2, -2.4, 2.4, 7.2]) {
    // double door with viewing panels, push plates and a frame
    box(1.72, 2.2, 0.08, x, 1.1, back + 0.02, metal);
    for (const s of [-1, 1]) {
      box(0.78, 2.08, 0.05, x + s * 0.4, 1.05, back + 0.06, door);
      box(0.2, 0.7, 0.02, x + s * 0.2, 1.45, back + 0.09, glass);
      box(0.1, 0.3, 0.02, x + s * 0.09, 1.0, back + 0.09, metal);
      box(0.74, 0.28, 0.01, x + s * 0.4, 0.2, back + 0.09, metal);
    }
  }
  for (const x of [-9.6, -4.8, 0, 4.8, 9.6]) {
    // handrail between the doors, a bench or a hand-rub dispenser
    box(2.7, 0.09, 0.05, x, 0.92, back + 0.1, rail);
    for (const s of [-1.2, 0, 1.2]) box(0.04, 0.05, 0.08, x + s, 0.92, back + 0.05, metal);
    box(0.13, 0.26, 0.1, x + 1.05, 1.3, back + 0.07, metal);
    box(1.6, 0.03, 0.4, x, 2.98, back + 0.9, light).receiveShadow = false;
  }
  return g;
}
