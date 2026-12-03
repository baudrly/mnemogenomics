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

/**
 * Camera distance that fits a box of `size`, centred on the origin, in a
 * perspective frustum.  A 420-mer is two orders of magnitude longer than a
 * 24-mer, so no fixed distance frames both: this is computed per sequence, and
 * the clip planes and the fog are then derived from it.  Leaving them fixed is
 * what used to render a long sequence as an empty panel — the geometry sat past
 * the far plane, and whatever survived was fogged into the background.
 *
 * The box is fitted rather than its circumscribed sphere, which for a compact
 * fold would stand the camera back by a factor of root three and spend most of
 * the viewport on empty space.  The horizontal and depth half-extents are both
 * taken as the larger of x and z, because the view auto-rotates about y and
 * must stay framed through the whole turn.
 *
 * @param {{x: number, y: number, z: number}} size box dimensions, world units
 * @param {number} fovDeg vertical field of view, degrees
 * @param {number} aspect viewport width / height
 * @param {number} [margin] padding factor, 1 = exactly inscribed
 * @returns {number} distance from the box centre
 */
export function fitDistance(size, fovDeg, aspect, margin = 1.08) {
  const vertical = THREE.MathUtils.degToRad(Math.max(fovDeg, 1e-3));
  const horizontal = 2 * Math.atan(Math.tan(vertical / 2) * Math.max(aspect, 1e-3));
  const halfY = Math.max(size.y, 1e-3) / 2;
  const halfSwept = Math.max(size.x, size.z, 1e-3) / 2;
  return (
    margin *
    (Math.max(halfY / Math.tan(vertical / 2), halfSwept / Math.tan(horizontal / 2)) +
      halfSwept)
  );
}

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

/** Deterministic PRNG, so a sequence always folds the same way. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** FNV-1a over the residues: the fold is a function of the sequence alone. */
function hashResidues(residues) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < residues.length; i += 1) {
    h = Math.imul(h ^ residues[i].charCodeAt(0), 16777619) >>> 0;
  }
  return h >>> 0;
}

/**
 * Axial length past which a duplex is wound onto a solenoid instead of being
 * drawn straight, in the same units as the rise per base.  Below it — roughly
 * 50 bp — a short oligo reads as the textbook straight duplex.  Above it a
 * straight rod is far longer than it is wide and collapses to a thread in a
 * landscape panel, so the helix axis is wrapped the way chromatin does it: the
 * extent then grows like the cube root of the length, and the panel shows a
 * compact object whose periodicity is still legible.  The default decode budget
 * is 220 tokens, which lands in the wrapped regime.
 */
const SOLENOID_ONSET = 18;

/** Target globule radius for a chain of n residues; compact folds go as n^1/3. */
function globuleRadius(n) {
  return 3.4 * Math.cbrt(Math.max(n, 1));
}

/**
 * Backbone coordinates.
 *
 * Nucleic acids: an ideal helix with the measured rise and twist per base of
 * B-DNA (3.38 A, 36 deg) or A-RNA (2.81 A, 32.7 deg), with the second strand of
 * a duplex offset by 180 degrees.  Long sequences are additionally wound onto a
 * solenoid, so the extent grows like the cube root of the length rather than
 * linearly.
 *
 * Protein: a space curve whose rise and twist per residue are interpolated
 * between alpha-helical (1.5 A, 100 deg) and extended-strand (3.3 A, 180 deg)
 * values according to the smoothed propensity difference, threaded along an
 * axis that random-walks under a restoring pull toward its own centroid, which
 * produces coils where the sequence is helix-forming, flatter zig-zags where it
 * is not, and a globule rather than a wire at any length.
 *
 * @returns {{points: THREE.Vector3[], second: THREE.Vector3[], paired: boolean,
 *   outward: THREE.Vector3[]}} `outward[i]` is the unit vector from the local
 *   helix axis to residue i, which is what orients a single strand's bases.
 */
export function backbone(residues, modality) {
  const n = residues.length;
  const points = [];
  const second = [];
  const outward = [];

  if (modality === "PROTEIN") {
    const helix = smooth(Array.from(residues, (r) => HELIX_PROPENSITY[r] ?? 0.8));
    const sheet = smooth(Array.from(residues, (r) => SHEET_PROPENSITY[r] ?? 0.8));
    const random = mulberry32(hashResidues(residues));
    const confinement = globuleRadius(n);
    const axis = new THREE.Vector3();
    const axisPath = [];
    const offsets = [];
    const direction = new THREE.Vector3(0, 1, 0);
    const target = new THREE.Vector3(0, 1, 0);
    const inward = new THREE.Vector3();
    const normal = new THREE.Vector3();
    const binormal = new THREE.Vector3();
    const REF = new THREE.Vector3(0, 0, 1);
    const REF_ALT = new THREE.Vector3(1, 0, 0);
    let angle = 0;

    for (let i = 0; i < n; i += 1) {
      const helical = Math.max(0, Math.min(1, (helix[i] - sheet[i]) * 1.6 + 0.5));
      const radius = 0.9 * helical + 0.12;
      const rise = 1.5 * helical + 3.3 * (1 - helical);
      angle += THREE.MathUtils.degToRad(100 * helical + 180 * (1 - helical));

      if (i % 8 === 0) {
        // A fresh heading, pulled back toward the centroid in proportion to
        // how far outside the target globule the chain has strayed.  Without
        // the restoring term the walk is ballistic and a long chain runs off
        // as a wire.
        target.set(random() * 2 - 1, random() * 2 - 1, random() * 2 - 1);
        if (target.lengthSq() < 1e-9) target.set(0, 1, 0);
        target.normalize();
        const strayed = axis.length() / confinement;
        inward.copy(axis).normalize().negate();
        target.addScaledVector(inward, Math.min(strayed * strayed, 2)).normalize();
        if (!Number.isFinite(target.x)) target.set(0, 1, 0);
      }
      // Ease onto the new heading instead of snapping, so the tube turns
      // through a fold rather than a kink.
      direction.lerp(target, 0.2).normalize();
      axis.addScaledVector(direction, rise * 0.42);

      normal.crossVectors(direction, REF);
      if (normal.lengthSq() < 1e-6) normal.crossVectors(direction, REF_ALT);
      normal.normalize();
      binormal.crossVectors(direction, normal).normalize();

      axisPath.push(axis.clone());
      offsets.push(
        normal
          .clone()
          .multiplyScalar(Math.cos(angle) * radius)
          .addScaledVector(binormal, Math.sin(angle) * radius)
      );
    }

    // The restoring pull keeps the walk from running away but does not pin its
    // extent, and the extent is what decides whether the panel shows a globule
    // or a wire.  So the axis is fitted to the target radius exactly, about its
    // own centroid, after the fact.  Only the long-range axis is scaled; the
    // per-residue offsets carry the local helix or strand geometry and are left
    // untouched, so secondary structure keeps its true size.
    const centroid = new THREE.Vector3();
    for (const point of axisPath) centroid.add(point);
    if (axisPath.length) centroid.divideScalar(axisPath.length);
    let extent = 0;
    for (const point of axisPath) extent = Math.max(extent, point.distanceTo(centroid));
    const shrink = extent > confinement ? confinement / extent : 1;
    for (let i = 0; i < axisPath.length; i += 1) {
      const placed = axisPath[i].sub(centroid).multiplyScalar(shrink).add(centroid);
      points.push(placed.add(offsets[i]));
      outward.push(offsets[i].normalize());
    }
    return { points, second: [], paired: false, outward };
  }

  const isRna = modality === "RNA";
  const rise = isRna ? 0.281 : 0.338;
  const twist = THREE.MathUtils.degToRad(isRna ? 32.7 : 36);
  const radius = isRna ? 1.15 : 1.0;

  // Solenoid parameters in units of the helix radius, close to the gyre spacing
  // of a chromatin solenoid.
  const coiled = n * rise > SOLENOID_ONSET;
  const solenoidRadius = 4.2 * radius;
  const pitch = 2.8 * radius;
  const perRadian = Math.hypot(solenoidRadius, pitch / (2 * Math.PI));
  const centre = new THREE.Vector3();
  const nrm = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const binormal = new THREE.Vector3();

  for (let i = 0; i < n; i += 1) {
    const y = i * rise;
    const angle = i * twist;
    if (coiled) {
      const theta = y / perRadian;
      const cos = Math.cos(theta);
      const sin = Math.sin(theta);
      centre.set(solenoidRadius * cos, (pitch * theta) / (2 * Math.PI), solenoidRadius * sin);
      // Radial-normal frame: orthonormal everywhere and free of the flips a
      // Frenet frame suffers, which keeps the base rungs from shearing.
      nrm.set(cos, 0, sin);
      tangent.set(-solenoidRadius * sin, pitch / (2 * Math.PI), solenoidRadius * cos).normalize();
      binormal.crossVectors(tangent, nrm).normalize();
    } else {
      centre.set(0, y, 0);
      nrm.set(1, 0, 0);
      binormal.set(0, 0, 1);
    }
    const offset = nrm
      .clone()
      .multiplyScalar(Math.cos(angle) * radius)
      .addScaledVector(binormal, Math.sin(angle) * radius);
    points.push(centre.clone().add(offset));
    if (!isRna) second.push(centre.clone().sub(offset));
    outward.push(offset.clone().normalize());
  }
  return { points, second, paired: !isRna, outward };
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
    // resize() re-fits, and it runs before the first show(), so this needs a
    // value from the start: the idle placeholder's own extent.
    this._size = new THREE.Vector3(14, 22, 14);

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
    // The fit depends on the aspect, so a resize has to re-fit, not just
    // re-project: a panel that narrows would otherwise crop the structure.
    this._frame(this._size);
  }

  /**
   * Point the camera at the origin from far enough away to see a box of `size`
   * centred there, and pull the clip planes and the fog along with it.
   */
  _frame(size) {
    this._size = size;
    const distance = fitDistance(size, this.camera.fov, this.camera.aspect);
    const reach = 0.5 * Math.hypot(size.x, size.y, size.z);
    this.camera.position.set(0, 0, distance);
    this.camera.near = Math.max(distance - reach * 1.5, distance / 1000);
    this.camera.far = distance + reach * 3;
    this.camera.updateProjectionMatrix();
    // Depth cue only: the near edge of the fog sits behind the structure's
    // midpoint, so the geometry is never fogged into the background.
    this.scene.fog.near = distance;
    this.scene.fog.far = distance + reach * 2.5;
    this.controls.minDistance = reach * 0.3;
    this.controls.maxDistance = this.camera.far * 0.9;
    this.controls.target.set(0, 0, 0);
    this.controls.update();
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
    // The transform is rebuilt by every show(); without this reset the
    // centring offset accumulated and walked the structure out of frame.
    this.group.position.set(0, 0, 0);
    this.group.rotation.set(0, 0, 0);
    this.group.scale.setScalar(1);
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
      this._frame(new THREE.Vector3(14, 22, 14));
      return { rendered: 0, truncated: false };
    }
    this.placeholder.visible = false;

    const { points, second, paired, outward } = backbone(residues, modality);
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
        // Single strand: the base points away from the local helix axis.  The
        // direction comes from the backbone's own frame, since once the helix
        // is wound onto a solenoid the axis is no longer the y axis.
        const away = outward[i];
        const mid = points[i].clone().addScaledVector(away, 0.6);
        quaternion.setFromUnitVectors(up, away);
        matrix.compose(mid, quaternion, scaleVector.set(certainty, 1, certainty));
      }
      instances.setMatrixAt(i, matrix);
      instances.setColorAt(i, colour);
    }
    instances.instanceMatrix.needsUpdate = true;
    if (instances.instanceColor) instances.instanceColor.needsUpdate = true;
    this.group.add(instances);

    // Centre and frame the structure.  The scale goes on *before* the box is
    // measured: Box3.setFromObject reports world coordinates, so measuring
    // first and scaling afterwards left the centre at centre * (scale - 1)
    // instead of at the origin.
    this.group.scale.setScalar(scale);
    const box = new THREE.Box3().setFromObject(this.group);
    this.group.position.copy(box.getCenter(new THREE.Vector3())).negate();
    this._frame(box.getSize(new THREE.Vector3()));

    return {
      rendered: residues.length,
      truncated: sequence.length > MAX_RESIDUES,
    };
  }

  setAutoRotate(enabled) {
    this.controls.autoRotate = enabled;
  }
}
