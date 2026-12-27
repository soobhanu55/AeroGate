import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { describe, grid, judge, verdict } from "../site/judge.js";

const read = (f) => readFileSync(new URL("../site/" + f, import.meta.url));
const model = JSON.parse(read("model.json")), parts = JSON.parse(read("parts.json"));
const load = (p) => { const b = read(`parts/${p.id}.bin`); return { a: Float64Array.from({ length: p.h * p.w }, (_, i) => b.readInt16LE(2 * i) / 1e4), h: p.h, w: p.w, mm: p.mm }; };

for (const p of parts) test(`${p.id}: browser and Python agree`, () => {
  const { numbers } = describe(load(p)), j = judge(model, numbers, p.plies, p.quasi);
  for (const [k, v] of Object.entries(numbers)) assert.ok(Math.abs(v - p.expect[k]) <= 1e-3 * Math.abs(p.expect[k]) + 1e-5, `${k}: ${v} instead of ${p.expect[k]}`);
  for (const k of ["estimate", "low", "high"]) assert.ok(Math.abs(j[k] - p.expect[k]) < 1, `${k}: ${j[k]} instead of ${p.expect[k]}`);
  assert.equal(j.unknown, p.expect.unknown);
  if (!p.with_references) return;
  const r = judge(model, numbers, p.plies, p.quasi, model.plate);
  for (const k of ["estimate", "low", "high", "distance"]) assert.ok(Math.abs(r[k] - p.with_references[k]) < 1, `with references, ${k}`);
});

test("no demo part above the limit is released", () => {
  for (const limit of [200, 300, 500]) for (const p of parts) if (p.area > limit) assert.notEqual(verdict(p.expect, limit), "release", p.id);
});

test("an unknown part always goes to ultrasound", () => assert.equal(verdict({ unknown: true, low: 0, high: 1 }, 300), "ultrasound"));

test("a fine scan is averaged and gaps are filled", () => {
  const a = new Float32Array(64).fill(2); a[5] = NaN;
  const g = grid(a, 8, 8, 0.0475);
  assert.deepEqual([g.h, g.w, g.mm], [2, 2, 0.19]); assert.ok(g.a.every((v) => Math.abs(v - 2) < 1e-9));
});

test("a flat healthy plate has no dent", () => {
  const h = 419, a = new Float64Array(h * h).map((_, i) => 0.0001 * (i % h));
  assert.ok(Math.abs(describe({ a, h, w: h, mm: 0.188 }).numbers.depth) < 1e-6);
});
