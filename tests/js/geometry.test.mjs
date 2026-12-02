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

import { BASE_COLOURS, MAX_RESIDUES, backbone, residueColour } from "../../web/js/structure3d.js";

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
