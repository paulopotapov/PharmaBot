import * as THREE from "three";
import { FullScreenQuad } from "three/examples/jsm/postprocessing/Pass.js";

const vertexShader = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 1.0, 1.0); }";
const quad = (fragmentShader: string, uniforms: Record<string, THREE.IUniform>, toneMapped = false) =>
  new THREE.ShaderMaterial({ vertexShader, fragmentShader, uniforms, toneMapped, depthTest: false, depthWrite: false });

/** For each pixel, how much of the space above the surface nearby geometry fills. */
const GATHER = /* glsl */ `
  #define SAMPLES 22
  varying vec2 vUv;
  uniform sampler2D depth;
  uniform mat4 inverseProjection;
  uniform vec2 size;
  uniform float focal, radius;

  vec3 at(vec2 uv) {
    vec4 p = inverseProjection * vec4(vec3(uv, texture2D(depth, uv).r) * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
  }
  /** The nearer neighbour of the two, so that normals stay right along outlines. */
  vec3 slope(vec3 p, vec2 step) {
    vec3 a = at(vUv + step) - p, b = p - at(vUv - step);
    return abs(a.z) < abs(b.z) ? a : b;
  }
  void main() {
    if (texture2D(depth, vUv).r >= 1.0) { gl_FragColor = vec4(1.0); return; }
    vec3 p = at(vUv);
    vec3 n = normalize(cross(slope(p, vec2(1.0 / size.x, 0.0)), slope(p, vec2(0.0, 1.0 / size.y))));
    float reach = min(radius * focal / -p.z, 0.25 * size.y);
    float turn = 6.2832 * fract(52.9829 * fract(dot(gl_FragCoord.xy, vec2(0.06711, 0.00584))));
    float sum = 0.0;
    for (int i = 0; i < SAMPLES; i++) {
      float k = (float(i) + 0.5) / float(SAMPLES);
      float angle = turn + float(i) * 2.39996;
      vec3 v = at(vUv + vec2(cos(angle), sin(angle)) * reach * k / size) - p;
      float near = max(0.0, 1.0 - dot(v, v) / (radius * radius));
      sum += near * max(0.0, dot(v, n) - 0.0015 * -p.z) / (length(v) + 0.004);
    }
    gl_FragColor = vec4(vec3(1.0 - min(1.0, 2.3 * sum / float(SAMPLES))), 1.0);
  }`;

/** Removes the grain of the few samples without crossing an edge in depth. */
const SMOOTH = /* glsl */ `
  varying vec2 vUv;
  uniform sampler2D image, depth;
  uniform vec2 step;
  uniform float near, far;
  float z(vec2 uv) { return near * far / (far - texture2D(depth, uv).r * (far - near)); }
  void main() {
    float centre = z(vUv), sum = 0.0, weight = 0.0;
    for (int i = -5; i <= 5; i++) {
      vec2 uv = vUv + float(i) * step;
      float w = exp(-0.08 * float(i * i) - 60.0 * abs(z(uv) - centre) / centre);
      sum += w * texture2D(image, uv).r;
      weight += w;
    }
    gl_FragColor = vec4(vec3(sum / weight), 1.0);
  }`;

const JOIN = /* glsl */ `
  varying vec2 vUv;
  uniform sampler2D image, shade;
  uniform float strength;
  void main() {
    vec3 colour = texture2D(image, vUv).rgb;
    float open = mix(1.0, texture2D(shade, vUv).r, strength);
    // light bounces between bright surfaces, so white panels darken less than black ones
    vec3 bounce = clamp(colour, 0.0, 1.0) * 0.45;
    gl_FragColor = vec4(colour * open / (1.0 - bounce * (1.0 - open)), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

/** Draws a scene with ambient occlusion: soft darkening where surfaces meet. */
export class Occlusion {
  /** 0 shows the plain picture and skips the extra work. */
  strength = 1;
  private scene = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType, samples: 4, depthTexture: new THREE.DepthTexture(1, 1, THREE.UnsignedIntType),
  });
  private shade = [0, 1].map(() => new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false }));
  private depth = { value: this.scene.depthTexture };
  private gather = quad(GATHER, {
    depth: this.depth, inverseProjection: { value: new THREE.Matrix4() }, size: { value: new THREE.Vector2() },
    focal: { value: 1 }, radius: { value: 0.17 },
  });
  private smooth = quad(SMOOTH, {
    depth: this.depth, image: { value: null }, step: { value: new THREE.Vector2() }, near: { value: 0 }, far: { value: 0 },
  });
  private join = quad(JOIN, {
    image: { value: this.scene.texture }, shade: { value: this.shade[0].texture }, strength: { value: 1 },
  }, true);
  private screen = new FullScreenQuad();

  constructor(private renderer: THREE.WebGLRenderer) {}

  /** Size in device pixels. */
  setSize(w: number, h: number) {
    for (const t of [this.scene, ...this.shade]) t.setSize(w, h);
    this.gather.uniforms.size.value.set(w, h);
  }

  render(scene: THREE.Scene, camera: THREE.PerspectiveCamera) {
    this.renderer.setRenderTarget(this.scene);
    this.renderer.render(scene, camera);
    this.join.uniforms.strength.value = this.strength;
    if (this.strength > 0) {
      const { width, height } = this.scene;
      this.gather.uniforms.inverseProjection.value.copy(camera.projectionMatrixInverse);
      this.gather.uniforms.focal.value = 0.5 * height * camera.projectionMatrix.elements[5];
      this.draw(this.gather, this.shade[0]);
      this.smooth.uniforms.near.value = camera.near;
      this.smooth.uniforms.far.value = camera.far;
      for (const [from, to, x, y] of [[0, 1, 1 / width, 0], [1, 0, 0, 1 / height]] as const) {
        this.smooth.uniforms.image.value = this.shade[from].texture;
        this.smooth.uniforms.step.value.set(x, y);
        this.draw(this.smooth, this.shade[to]);
      }
    }
    this.draw(this.join, null);
  }

  private draw(material: THREE.Material, target: THREE.WebGLRenderTarget | null) {
    this.screen.material = material;
    this.renderer.setRenderTarget(target);
    this.screen.render(this.renderer);
  }

  dispose() {
    this.scene.depthTexture?.dispose();
    for (const t of [this.scene, ...this.shade]) t.dispose();
    for (const m of [this.gather, this.smooth, this.join]) m.dispose();
    this.screen.dispose();
  }
}
