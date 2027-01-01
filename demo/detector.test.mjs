import test from "node:test";
import assert from "node:assert/strict";
import { rms, noiseThreshold, InterruptionDetector } from "./detector.mjs";

test("RMS of silence and symmetric amplitude", () => {
  assert.equal(rms(new Float32Array(20)), 0);
  assert.equal(rms([-.5, .5, -.5, .5]), .5);
});
test("quiet calibration retains a minimum threshold", () => {
  assert.equal(noiseThreshold([0, .001, .002]), .015);
  assert.equal(noiseThreshold([.03, .03]), .105);
});
test("short spike does not interrupt", () => {
  const d = new InterruptionDetector(.1, 140);
  assert.equal(d.update(.2, 0, true), null);
  assert.equal(d.update(.05, 80, true), null);
  assert.equal(d.update(.2, 150, true), null);
  assert.equal(d.update(.2, 200, true), null);
});
test("sustained sound triggers once and reports observed hold", () => {
  const d = new InterruptionDetector(.1, 140);
  assert.equal(d.update(.2, 0, true), null);
  assert.equal(d.update(.2, 139, true), null);
  assert.deepEqual(d.update(.2, 160, true), {onsetMs:0, detectedMs:160, thresholdHoldMs:160});
  assert.equal(d.update(.2, 200, true), null);
});
test("no speech playback means no interruption; next turn resets", () => {
  const d = new InterruptionDetector(.1, 140);
  assert.equal(d.update(.2, 0, false), null);
  assert.equal(d.update(.2, 1000, false), null);
  assert.equal(d.update(.2, 1010, true), null);
  assert.equal(d.update(.2, 1160, true).thresholdHoldMs, 150);
  assert.equal(d.update(.2, 1170, false), null);
  assert.equal(d.update(.2, 1200, true), null);
  assert.equal(d.update(.2, 1340, true).thresholdHoldMs, 140);
});
