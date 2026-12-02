/**
 * Three-dimensional view of a generated sequence.
 *
 * What this is: a *schematic* rendering driven by the residue string and by the
 * model's own per-token confidence.  Nucleic acids are drawn as their canonical
 * helix (B-form parameters for DNA, A-form for RNA); a protein is drawn as a
 * backbone whose local geometry follows per-residue secondary-structure
 * propensities and whose colour follows hydrophobicity.
 *
 * What this is *not*: a structure prediction.  Nothing here solves a fold; the
 * geometry is a cartoon chosen to make composition, periodicity and the model's
 * confidence legible at a glance.  The UI says so next to the canvas, and it
 * matters that it does.
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

/** Base colours, consistent with the sequence track in the output panel. */
export const BASE_COLOURS = {
  A: 0x4ade80,
  C: 0x60a5fa,
  G: 0xfbbf24,
  T: 0xf87171,
  U: 0xf472b6,
  N: 0x94a3b8,
};

/** Kyte-Doolittle hydropathy, used for the protein colour ramp. */
const HYDROPATHY = {
  I: 4.5, V: 4.2, L: 3.8, F: 2.8, C: 2.5, M: 1.9, A: 1.8, G: -0.4, T: -0.7,
  S: -0.8, W: -0.9, Y: -1.3, P: -1.6, H: -3.2, E: -3.5, Q: -3.5, D: -3.5,
  N: -3.5, K: -3.9, R: -4.5,
};

/** Chou-Fasman-style propensities: >1 favours the conformation. */
const HELIX_PROPENSITY = {
  E: 1.51, M: 1.45, A: 1.42, L: 1.21, K: 1.16, F: 1.13, Q: 1.11, W: 1.08,
  I: 1.08, V: 1.06, D: 1.01, H: 1.0, R: 0.98, T: 0.83, S: 0.77, C: 0.7,
  Y: 0.69, N: 0.67, P: 0.57, G: 0.57,
};
const SHEET_PROPENSITY = {
  V: 1.7, I: 1.6, Y: 1.47, C: 1.19, W: 1.37, F: 1.38, L: 1.3, T: 1.19,
  M: 1.05, A: 0.83, R: 0.93, G: 0.75, D: 0.54, K: 0.74, S: 0.75, H: 0.87,
  N: 0.89, Q: 1.1, P: 0.55, E: 0.37,
};

export const MAX_RESIDUES = 420;

function lerpColour(a, b, t) {
  return new THREE.Color(a).lerp(new THREE.Color(b), Math.max(0, Math.min(1, t)));
}

export function residueColour(residue, modality) {
  if (modality === "PROTEIN") {
    const score = HYDROPATHY[residue];
    if (score === undefined) return new THREE.Color(0x94a3b8);
    // Hydrophilic (blue) -> hydrophobic (amber).
    return lerpColour(0x38bdf8, 0xf59e0b, (score + 4.5) / 9);
  }
  return new THREE.Color(BASE_COLOURS[residue] ?? BASE_COLOURS.N);
}

/** Smoothed propensity, so short runs do not flip the geometry every residue. */
function smooth(values, window = 4) {
  const out = new Float32Array(values.length);
  for (let i = 0; i < values.length; i += 1) {
    let sum = 0;
    let n = 0;
    for (let j = Math.max(0, i - window); j <= Math.min(values.length - 1, i + window); j += 1) {
      sum += values[j];
      n += 1;
    }
    out[i] = sum / n;
  }
  return out;
}

/**
 * Backbone coordinates.
 *
 * Nucleic acids: an ideal helix with the measured rise and twist per base of
 * B-DNA (3.38 A, 36 deg) or A-RNA (2.81 A, 32.7 deg), with the second strand of
 * a duplex offset by 180 degrees.
 *
 * Protein: a space curve whose rise and twist per residue are interpolated
 * between alpha-helical (1.5 A, 100 deg) and extended-strand (3.3 A, 180 deg)
 * values according to the smoothed propensity difference, which produces coils
 * where the sequence is helix-forming and flatter zig-zags where it is not.
 */
export function backbone(residues, modality) {
  const n = residues.length;
  const points = [];
  const second = [];

  if (modality === "PROTEIN") {
    const helix = smooth(Array.from(residues, (r) => HELIX_PROPENSITY[r] ?? 0.8));
    const sheet = smooth(Array.from(residues, (r) => SHEET_PROPENSITY[r] ?? 0.8));
    let angle = 0;
    let height = 0;
    const centre = new THREE.Vector3();
    let drift = new THREE.Vector3(1, 0, 0);
    for (let i = 0; i < n; i += 1) {
      const helical = Math.max(0, Math.min(1, (helix[i] - sheet[i]) * 1.6 + 0.5));
      const radius = 0.9 * helical + 0.12;
      const rise = 1.5 * helical + 3.3 * (1 - helical);
      const twist = THREE.MathUtils.degToRad(100 * helical + 180 * (1 - helical));
      angle += twist;
      height += rise * 0.42;
      // Slow random-walk drift of the axis, so a long chain folds back on
      // itself instead of running off to infinity.
      if (i % 24 === 0) {
        drift = new THREE.Vector3(
          Math.sin(i * 0.7) * 0.5,
          1,
          Math.cos(i * 0.4) * 0.5
        ).normalize();
      }
      centre.addScaledVector(drift, rise * 0.12);
      points.push(
        new THREE.Vector3(
          Math.cos(angle) * radius + centre.x,
          height * 0.6 + centre.y * 0.6,
          Math.sin(angle) * radius + centre.z
        )
      );
    }
    return { points, second: [], paired: false };
  }

  const isRna = modality === "RNA";
  const rise = isRna ? 0.281 : 0.338;
  const twist = THREE.MathUtils.degToRad(isRna ? 32.7 : 36);
  const radius = isRna ? 1.15 : 1.0;
  for (let i = 0; i < n; i += 1) {
    const angle = i * twist;
    const y = i * rise;
    points.push(new THREE.Vector3(Math.cos(angle) * radius, y, Math.sin(angle) * radius));
    if (!isRna) {
      second.push(
        new THREE.Vector3(
          Math.cos(angle + Math.PI) * radius,
          y,
          Math.sin(angle + Math.PI) * radius
        )
      );
    }
  }
  return { points, second, paired: !isRna };
}

export class StructureView {
  constructor(canvas, { background = 0x070b14 } = {}) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(background);
    this.scene.fog = new THREE.Fog(background, 28, 96);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 400);
    this.camera.position.set(0, 0, 34);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.9;
    this.controls.enablePan = false;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 1.5);
    key.position.set(6, 10, 14);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x6ee7ff, 0.9);
    rim.position.set(-9, -4, -8);
    this.scene.add(rim);

    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.placeholder = this._buildPlaceholder();
    this.scene.add(this.placeholder);

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(canvas.parentElement ?? canvas);
    this.resize();
    this._animate = this._animate.bind(this);
    this._running = true;
    this._animate();
  }

  _buildPlaceholder() {
    // An idle B-DNA fragment, so the panel is never an empty box.
    const group = new THREE.Group();
    const { points, second } = backbone("ACGTACGTACGTACGTACGTACGTAC".split(""), "DNA");
    for (const strand of [points, second]) {
      const curve = new THREE.CatmullRomCurve3(strand);
      const mesh = new THREE.Mesh(
        new THREE.TubeGeometry(curve, strand.length * 4, 0.12, 10, false),
        new THREE.MeshStandardMaterial({
          color: 0x2b3a55,
          roughness: 0.45,
          metalness: 0.25,
          transparent: true,
          opacity: 0.6,
        })
      );
      group.add(mesh);
    }
    group.scale.setScalar(2.4);
    group.position.y = -10;
    return group;
  }

  resize() {
    const parent = this.canvas.parentElement ?? this.canvas;
    const width = Math.max(parent.clientWidth, 1);
    const height = Math.max(parent.clientHeight, 1);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  _animate() {
    if (!this._running) return;
    this.controls.update();
    if (this.placeholder.visible) this.placeholder.rotation.y += 0.002;
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(this._animate);
  }

  dispose() {
    this._running = false;
    this._resizeObserver.disconnect();
    this.clear();
    this.renderer.dispose();
  }

  clear() {
    while (this.group.children.length) {
      const child = this.group.children.pop();
      child.geometry?.dispose();
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material?.dispose();
    }
  }

  /**
   * Render a sequence.
   *
   * @param {string} sequence residue string
   * @param {string} modality DNA | RNA | PROTEIN
   * @param {number[]} [confidence] per-residue probabilities in [0, 1]; drives
   *   the radius and emissive intensity, so uncertain stretches look thin and dim
   */
  show(sequence, modality, confidence = null) {
    this.clear();
    const residues = sequence.toUpperCase().replace(/[^A-Z*-]/g, "").slice(0, MAX_RESIDUES).split("");
    if (residues.length < 2) {
      this.placeholder.visible = true;
      return { rendered: 0, truncated: false };
    }
    this.placeholder.visible = false;

    const { points, second, paired } = backbone(residues, modality);
    const strands = paired ? [points, second] : [points];
    const scale = modality === "PROTEIN" ? 2.0 : 2.6;

    for (const strand of strands) {
      const curve = new THREE.CatmullRomCurve3(strand);
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, Math.min(strand.length * 6, 2400), 0.17, 12, false),
        new THREE.MeshStandardMaterial({
          color: modality === "PROTEIN" ? 0xcbd5e1 : 0x64748b,
          roughness: 0.35,
          metalness: 0.35,
        })
      );
      this.group.add(tube);
    }

    // One instanced mesh for the residues: a few hundred draw calls would stall
    // the frame, one instanced call does not.
    const geometry =
      modality === "PROTEIN"
        ? new THREE.IcosahedronGeometry(0.34, 1)
        : new THREE.CylinderGeometry(0.1, 0.1, paired ? 1.9 : 0.95, 8);
    const material = new THREE.MeshStandardMaterial({
      roughness: 0.3,
      metalness: 0.2,
      emissiveIntensity: 0.6,
    });
    const instances = new THREE.InstancedMesh(geometry, material, residues.length);
    const matrix = new THREE.Matrix4();
    const quaternion = new THREE.Quaternion();
    const up = new THREE.Vector3(0, 1, 0);
    const scaleVector = new THREE.Vector3();

    for (let i = 0; i < residues.length; i += 1) {
      const probability = confidence && confidence[i] !== undefined ? confidence[i] : 1;
      const certainty = 0.35 + 0.65 * Math.max(0, Math.min(1, probability));
      const colour = residueColour(residues[i], modality).multiplyScalar(0.55 + 0.45 * certainty);

      if (modality === "PROTEIN") {
        matrix.makeTranslation(points[i].x, points[i].y, points[i].z);
        scaleVector.setScalar(certainty);
        matrix.scale(scaleVector);
      } else if (paired) {
        const mid = points[i].clone().add(second[i]).multiplyScalar(0.5);
        const axis = second[i].clone().sub(points[i]).normalize();
        quaternion.setFromUnitVectors(up, axis);
        matrix.compose(mid, quaternion, scaleVector.set(certainty, 1, certainty));
      } else {
        // Single strand: the base points outwards from the helix axis.
        const outward = new THREE.Vector3(points[i].x, 0, points[i].z).normalize();
        const mid = points[i].clone().addScaledVector(outward, 0.6);
        quaternion.setFromUnitVectors(up, outward);
        matrix.compose(mid, quaternion, scaleVector.set(certainty, 1, certainty));
      }
      instances.setMatrixAt(i, matrix);
      instances.setColorAt(i, colour);
    }
    instances.instanceMatrix.needsUpdate = true;
    if (instances.instanceColor) instances.instanceColor.needsUpdate = true;
    this.group.add(instances);

    // Centre and frame the structure.
    const box = new THREE.Box3().setFromObject(this.group);
    const centre = box.getCenter(new THREE.Vector3());
    this.group.position.sub(centre.multiplyScalar(1));
    this.group.scale.setScalar(scale);
    const size = box.getSize(new THREE.Vector3()).length() * scale;
    this.camera.position.set(0, 0, Math.max(size * 0.62, 12));
    this.controls.target.set(0, 0, 0);
    this.controls.update();

    return {
      rendered: residues.length,
      truncated: sequence.length > MAX_RESIDUES,
    };
  }

  setAutoRotate(enabled) {
    this.controls.autoRotate = enabled;
  }
}
