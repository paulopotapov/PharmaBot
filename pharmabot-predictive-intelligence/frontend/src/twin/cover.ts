/** Studio picture of one robot, for covers. Open /cover.html on the dev server; it is not part of the build. */
import * as THREE from "three";
import { CONTACT, RobotModel, Stage, loadModel } from "./robot";

const stage = new Stage(document.getElementById("stage")!);
const { scene, camera } = stage;
/** A round gradient, as the backdrop and as the fading edge of the floor. */
function glow(inner: string, outer: string, w: number, h: number, x: number, y: number, reach: number) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const g = ctx.createRadialGradient(x * w, y * h, 0, x * w, y * h, reach * w);
  g.addColorStop(0, inner);
  g.addColorStop(1, outer);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}
scene.background = glow("#6f929b", "#1b2d3a", 1920, 1080, 0.52, 0.42, 0.55);
scene.environmentIntensity = 0.62;

const robot = new RobotModel(await loadModel());
robot.root.traverse((o) => {
  if (o instanceof THREE.Mesh && o.name !== "expression" && o.name !== CONTACT) o.castShadow = o.receiveShadow = true;
});
scene.add(robot.root);

// a polished floor: the same robot upside down below a nearly closed surface
const mirror = new RobotModel(await loadModel());
mirror.root.getObjectByName(CONTACT)!.visible = false;
const below = new THREE.Group();
below.scale.y = -1;
below.add(mirror.root);
scene.add(below);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(7, 7), new THREE.MeshStandardMaterial({
  color: "#56707c", roughness: 0.55, transparent: true, opacity: 0.97,
  alphaMap: glow("#ffffff", "#000000", 512, 512, 0.5, 0.5, 0.5),
}));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
stage.sun(-3, 3.2, 2.2, 2, 3);

camera.fov = 18;
stage.onResize = () => {
  camera.position.set(-1.85, 1.2, 3.0);
  camera.lookAt(0.08, 0.6, 0);
};
stage.onResize();
stage.invalidate();
(window as unknown as { ready: boolean }).ready = true;
