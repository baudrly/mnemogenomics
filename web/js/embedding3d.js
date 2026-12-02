/**
 * Interactive 3D view of the model's representation space.
 *
 * Points are held-out records, placed at the first three principal components of
 * their pooled final-layer hidden state (computed offline by
 * `mnemogenomics embed`, which also records how much variance those three
 * components actually carry -- shown in the caption, because a 3D scatter of a
 * 192-dimensional space is otherwise easy to over-read).
 *
 * Hovering identifies a record; clicking sends it back to the caller, which
 * loads it into the input box.
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const PALETTE = [
  0x6ee7ff, 0xf59e0b, 0xa78bfa, 0x4ade80, 0xf87171, 0xfbbf24, 0x38bdf8,
  0xfb7185, 0x34d399, 0xc084fc, 0xfacc15, 0x2dd4bf,
];

export class EmbeddingView {
  constructor(canvas, { onSelect = null } = {}) {
    this.canvas = canvas;
    this.onSelect = onSelect;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x05080f);

    this.camera = new THREE.PerspectiveCamera(48, 1, 0.1, 2000);
    this.camera.position.set(2.6, 2.0, 3.4);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.55;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const light = new THREE.DirectionalLight(0xffffff, 1.1);
    light.position.set(4, 6, 8);
    this.scene.add(light);

    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.scene.add(this._buildAxes());

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-10, -10);
    this.hovered = -1;
    this.points = null;
    this.data = null;
    this.labelKey = "modality";
    this.legend = [];

    canvas.addEventListener("pointermove", (event) => this._onPointerMove(event));
    canvas.addEventListener("pointerleave", () => {
      this.pointer.set(-10, -10);
    });
    canvas.addEventListener("click", () => {
      if (this.hovered >= 0 && this.onSelect) this.onSelect(this._record(this.hovered));
    });

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(canvas.parentElement ?? canvas);
    this.resize();
    this._animate = this._animate.bind(this);
    this._running = true;
    this._animate();
  }

  _buildAxes() {
    const group = new THREE.Group();
    const material = new THREE.LineBasicMaterial({ color: 0x1e2a3f, transparent: true, opacity: 0.8 });
    const span = 2.4;
    for (const axis of [
      [new THREE.Vector3(-span, 0, 0), new THREE.Vector3(span, 0, 0)],
      [new THREE.Vector3(0, -span, 0), new THREE.Vector3(0, span, 0)],
      [new THREE.Vector3(0, 0, -span), new THREE.Vector3(0, 0, span)],
    ]) {
      group.add(
        new THREE.Line(new THREE.BufferGeometry().setFromPoints(axis), material)
      );
    }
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

  _onPointerMove(event) {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1
    );
  }

  _record(index) {
    const labels = {};
    for (const [key, values] of Object.entries(this.data.labels)) labels[key] = values[index];
    return {
      index,
      id: this.data.ids[index],
      text: this.data.texts[index],
      labels,
    };
  }

  /** @param {object} bundle parsed `embeddings.json` */
  load(bundle) {
    this.data = bundle;
    this._rebuild();
  }

  setLabelKey(key) {
    if (!this.data?.labels[key]) return;
    this.labelKey = key;
    this._rebuild();
  }

  _rebuild() {
    while (this.group.children.length) {
      const child = this.group.children.pop();
      child.geometry?.dispose();
      child.material?.dispose();
    }
    const projection = this.data.projection;
    const n = projection.length;
    if (!n) return;

    // Normalise the projection into a unit-ish box so the camera framing is
    // independent of the embedding scale.
    const extent = [0, 1, 2].map((axis) => {
      const values = projection.map((p) => p[axis] ?? 0);
      return Math.max(Math.abs(Math.min(...values)), Math.abs(Math.max(...values))) || 1;
    });
    const spread = Math.max(...extent);

    const labels = this.data.labels[this.labelKey] ?? [];
    const unique = [...new Set(labels)].sort(
      (a, b) =>
        labels.filter((l) => l === b).length - labels.filter((l) => l === a).length ||
        String(a).localeCompare(String(b))
    );
    const top = unique.slice(0, PALETTE.length - 1);
    const colourOf = (label) => {
      const index = top.indexOf(label);
      return index >= 0 ? PALETTE[index] : 0x475569;
    };
    this.legend = [...top.map((label, i) => ({ label, colour: PALETTE[i] }))];
    if (unique.length > top.length) this.legend.push({ label: "other", colour: 0x475569 });

    const geometry = new THREE.SphereGeometry(0.03, 10, 10);
    const material = new THREE.MeshStandardMaterial({ roughness: 0.4, metalness: 0.1 });
    const instances = new THREE.InstancedMesh(geometry, material, n);
    const matrix = new THREE.Matrix4();
    this.positions = new Float32Array(n * 3);
    for (let i = 0; i < n; i += 1) {
      const [x = 0, y = 0, z = 0] = projection[i];
      const px = (x / spread) * 2;
      const py = (y / spread) * 2;
      const pz = (z / spread) * 2;
      this.positions[i * 3] = px;
      this.positions[i * 3 + 1] = py;
      this.positions[i * 3 + 2] = pz;
      matrix.makeTranslation(px, py, pz);
      instances.setMatrixAt(i, matrix);
      instances.setColorAt(i, new THREE.Color(colourOf(labels[i])));
    }
    instances.instanceMatrix.needsUpdate = true;
    if (instances.instanceColor) instances.instanceColor.needsUpdate = true;
    this.points = instances;
    this.group.add(instances);

    this.highlight = new THREE.Mesh(
      new THREE.SphereGeometry(0.075, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85 })
    );
    this.highlight.visible = false;
    this.group.add(this.highlight);
  }

  _animate() {
    if (!this._running) return;
    this.controls.update();
    if (this.points) {
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObject(this.points);
      const index = hits.length ? hits[0].instanceId : -1;
      if (index !== this.hovered) {
        this.hovered = index ?? -1;
        if (this.hovered >= 0) {
          this.highlight.position.set(
            this.positions[this.hovered * 3],
            this.positions[this.hovered * 3 + 1],
            this.positions[this.hovered * 3 + 2]
          );
          this.highlight.visible = true;
          this.canvas.style.cursor = "pointer";
          this.onHover?.(this._record(this.hovered));
        } else {
          this.highlight.visible = false;
          this.canvas.style.cursor = "grab";
          this.onHover?.(null);
        }
      }
    }
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(this._animate);
  }

  dispose() {
    this._running = false;
    this._resizeObserver.disconnect();
    this.renderer.dispose();
  }
}
