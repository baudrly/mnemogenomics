/**
 * Tests for the 3D geometry that cannot be eyeballed from a terminal.
 *
 * `StructureView` itself needs WebGL, but the geometry it renders is pure maths
 * and is checked here: helix parameters against the published B-DNA and A-RNA
 * values, finiteness (one NaN coordinate makes a whole mesh vanish in the
 * browser, silently), and the colour mapping.
 *
 * Run with: node tests/js/geometry.test.mjs
 */

import assert from "node:assert/strict";
import process from "node:process";

import {
  BASE_COLOURS,
  MAX_RESIDUES,
  backbone,
  fitDistance,
  residueColour,
} from "../../web/js/structure3d.js";

let failures = 0;
function test(name, fn) {
  try {
    fn();
    console.log(`PASS  ${name}`);
  } catch (error) {
    failures += 1;
    console.log(`FAIL  ${name}\n      ${error.message}`);
  }
}

const sequence = (alphabet, n) =>
  Array.from({ length: n }, (_, i) => alphabet[i % alphabet.length]);

test("DNA backbone is a duplex with B-form rise and twist", () => {
  const residues = sequence("ACGT", 40);
  const { points, second, paired } = backbone(residues, "DNA");
  assert.equal(paired, true);
  assert.equal(points.length, 40);
  assert.equal(second.length, 40);

  // Rise per base pair: 3.38 A, in the nanometre-ish units used by the scene.
  const rise = points[1].y - points[0].y;
  assert.ok(Math.abs(rise - 0.338) < 1e-6, `rise ${rise}`);

  // 36 degrees of twist per base: a full turn every ten bases.
  const angleOf = (p) => Math.atan2(p.z, p.x);
  let delta = angleOf(points[1]) - angleOf(points[0]);
  if (delta < 0) delta += 2 * Math.PI;
  assert.ok(Math.abs(delta - (36 * Math.PI) / 180) < 1e-6, `twist ${delta}`);
  assert.ok(
    Math.abs(points[10].x - points[0].x) < 1e-9 && Math.abs(points[10].z - points[0].z) < 1e-9,
    "ten bases should complete one turn"
  );

  // The two strands are antipodal at every position.
  for (let i = 0; i < residues.length; i += 1) {
    assert.ok(Math.abs(points[i].y - second[i].y) < 1e-9);
    assert.ok(Math.abs(points[i].x + second[i].x) < 1e-9);
    assert.ok(Math.abs(points[i].z + second[i].z) < 1e-9);
  }
});

test("RNA backbone is single-stranded with A-form parameters", () => {
  const { points, second, paired } = backbone(sequence("ACGU", 30), "RNA");
  assert.equal(paired, false);
  assert.equal(second.length, 0);
  const rise = points[1].y - points[0].y;
  assert.ok(Math.abs(rise - 0.281) < 1e-6, `rise ${rise}`);
  let delta = Math.atan2(points[1].z, points[1].x) - Math.atan2(points[0].z, points[0].x);
  if (delta < 0) delta += 2 * Math.PI;
  assert.ok(Math.abs(delta - (32.7 * Math.PI) / 180) < 1e-6, `twist ${delta}`);
});

test("protein backbone responds to secondary-structure propensity", () => {
  // Poly-glutamate is strongly helix-forming; poly-valine favours an extended
  // strand.  The helical chain must therefore be more tightly wound: more turns
  // and less end-to-end extension per residue.
  const helical = backbone(sequence("E", 60), "PROTEIN").points;
  const extended = backbone(sequence("V", 60), "PROTEIN").points;
  const spanOf = (points) => points[points.length - 1].distanceTo(points[0]) / points.length;
  assert.ok(
    spanOf(helical) < spanOf(extended),
    `helix ${spanOf(helical).toFixed(3)} should be more compact than strand ${spanOf(extended).toFixed(3)}`
  );
  const radiusOf = (points) =>
    points.reduce((sum, p, i) => sum + Math.hypot(p.x - points[0].x, p.z - points[0].z), 0) /
    points.length;
  assert.ok(radiusOf(helical) > 0, "a helix should have a non-zero radius");
});

test("no coordinate is NaN or infinite, for any modality or residue", () => {
  const cases = [
    ["DNA", "ACGTNRYKMSWBDHV-"],
    ["RNA", "ACGUNRYKMSWBDHV-"],
    ["PROTEIN", "ACDEFGHIKLMNPQRSTVWYBZXJOU*-"],
  ];
  for (const [modality, alphabet] of cases) {
    const { points, second } = backbone(sequence(alphabet, 120), modality);
    for (const strand of [points, second]) {
      for (const point of strand) {
        assert.ok(
          Number.isFinite(point.x) && Number.isFinite(point.y) && Number.isFinite(point.z),
          `${modality}: non-finite coordinate ${point.x},${point.y},${point.z}`
        );
      }
    }
  }
});

test("very short and single-residue inputs do not throw", () => {
  for (const modality of ["DNA", "RNA", "PROTEIN"]) {
    assert.equal(backbone(["A"], modality).points.length, 1);
    assert.equal(backbone([], modality).points.length, 0);
  }
});

test("a long chain stays within a bounded volume", () => {
  // The axis drift must not let a long protein run off to infinity, or the
  // camera framing collapses.
  const { points } = backbone(sequence("ACDEFGHIKLMNPQRSTVWY", MAX_RESIDUES), "PROTEIN");
  const extent = Math.max(
    ...points.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)))
  );
  assert.ok(extent < 400, `extent ${extent} is too large to frame`);
});

test("a short duplex is drawn straight, not wrapped", () => {
  // Below the solenoid onset the view must still be the textbook duplex: the
  // helix axis stays on y, so x and z never leave the helix radius.
  const { points } = backbone(sequence("ACGT", 40), "DNA");
  for (const point of points) {
    assert.ok(Math.hypot(point.x, point.z) <= 1.001, "short duplex left the y axis");
  }
});

test("extent grows sublinearly, so a long sequence is not a thread", () => {
  // The bug this pins: a straight 420-mer is ~100x longer than it is wide and
  // renders as a hairline, or vanishes past the far plane entirely.
  const extent = (residues, modality) => {
    const { points } = backbone(residues, modality);
    let lo = Infinity;
    let hi = -Infinity;
    let wide = 0;
    for (const p of points) {
      lo = Math.min(lo, p.y);
      hi = Math.max(hi, p.y);
      wide = Math.max(wide, Math.hypot(p.x, p.z));
    }
    return { length: hi - lo, aspect: (hi - lo) / Math.max(2 * wide, 1e-6) };
  };
  for (const [modality, alphabet] of [["DNA", "ACGT"], ["RNA", "ACGU"]]) {
    const short = extent(sequence(alphabet, 40), modality);
    const long = extent(sequence(alphabet, MAX_RESIDUES), modality);
    const grew = long.length / short.length;
    assert.ok(grew < 4, `${modality} extent grew ${grew.toFixed(1)}x for 10.5x the residues`);
    assert.ok(long.aspect < 6, `${modality} is still a rod: aspect ${long.aspect.toFixed(1)}`);
  }
  const protein = extent(sequence("MKVLAAGIVGLNLGGWLTEQ", MAX_RESIDUES), "PROTEIN");
  assert.ok(protein.aspect < 6, `protein is a wire: aspect ${protein.aspect.toFixed(1)}`);
});

test("the fold is a pure function of the sequence", () => {
  // The protein axis is a random walk; a non-deterministic one would reshape
  // the panel on every re-render of the same sequence.
  const residues = sequence("MKVLAAGIVGLNLGGWLTEQFRDSAYKPNM", 120);
  const a = backbone(residues, "PROTEIN").points;
  const b = backbone([...residues], "PROTEIN").points;
  assert.equal(a.length, b.length);
  for (let i = 0; i < a.length; i += 1) {
    assert.ok(a[i].distanceTo(b[i]) < 1e-12, `residue ${i} moved between renders`);
  }
  const other = backbone(sequence("GGPPSSGGPPSS", 120), "PROTEIN").points;
  let moved = 0;
  for (let i = 0; i < a.length; i += 1) if (a[i].distanceTo(other[i]) > 1e-6) moved += 1;
  assert.ok(moved > a.length / 2, "a different sequence folded identically");
});

test("outward vectors are unit length and leave the local axis", () => {
  for (const [modality, alphabet] of [["DNA", "ACGT"], ["RNA", "ACGU"], ["PROTEIN", "MKVLAG"]]) {
    const { points, outward } = backbone(sequence(alphabet, 90), modality);
    assert.equal(outward.length, points.length, `${modality} outward length`);
    for (const vector of outward) {
      assert.ok(Number.isFinite(vector.x + vector.y + vector.z), `${modality} outward is NaN`);
      assert.ok(Math.abs(vector.length() - 1) < 1e-6, `${modality} outward is not a unit vector`);
    }
  }
});

test("fitDistance frames a box inside the frustum", () => {
  const fov = 42;
  for (const aspect of [0.6, 1, 2.2]) {
    for (const size of [
      { x: 2, y: 2, z: 2 },
      { x: 9, y: 140, z: 9 },
      { x: 30, y: 12, z: 30 },
    ]) {
      const distance = fitDistance(size, fov, aspect);
      const vertical = (fov * Math.PI) / 180;
      const horizontal = 2 * Math.atan(Math.tan(vertical / 2) * aspect);
      // Worst case: the nearest face, with x and z swapped by the auto-spin.
      const swept = Math.max(size.x, size.z) / 2;
      const near = distance - swept;
      assert.ok(near > 0, "camera is inside the structure");
      assert.ok(
        near * Math.tan(vertical / 2) >= size.y / 2,
        `clipped vertically at aspect ${aspect}`
      );
      assert.ok(near * Math.tan(horizontal / 2) >= swept, `clipped horizontally at aspect ${aspect}`);
    }
  }
  const small = fitDistance({ x: 4, y: 4, z: 4 }, fov, 1.5);
  const large = fitDistance({ x: 40, y: 40, z: 40 }, fov, 1.5);
  assert.ok(large > small * 9, "distance does not track the size it must frame");
  assert.ok(Number.isFinite(fitDistance({ x: 0, y: 0, z: 0 }, fov, 1.5)), "degenerate box");
});

test("residue colours are distinct per base and follow hydropathy", () => {
  const seen = new Set();
  for (const base of ["A", "C", "G", "T", "U"]) {
    const colour = residueColour(base, "DNA").getHex();
    assert.equal(colour, BASE_COLOURS[base], `${base} should use its legend colour`);
    seen.add(colour);
  }
  assert.equal(seen.size, 5, "the five bases should be visually distinct");

  // Isoleucine is the most hydrophobic residue, arginine the least: they must
  // sit at opposite ends of the ramp.
  const hydrophobic = residueColour("I", "PROTEIN");
  const hydrophilic = residueColour("R", "PROTEIN");
  assert.ok(hydrophobic.r > hydrophilic.r, "hydrophobic should be warmer");
  assert.ok(hydrophilic.b > hydrophobic.b, "hydrophilic should be cooler");
  // An unknown residue falls back to the neutral slate rather than throwing.
  // Compared as a hex value, because three.js stores colours in linear space
  // and the per-channel values are therefore not the sRGB ones.
  assert.equal(residueColour("?", "PROTEIN").getHex(), 0x94a3b8);
  assert.equal(residueColour("?", "DNA").getHex(), BASE_COLOURS.N);
});

console.log(failures === 0 ? "\nall geometry checks passed" : `\n${failures} failed`);
process.exit(failures === 0 ? 0 : 1);
