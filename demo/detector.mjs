// Interruption baseline: sustained microphone energy, not trained LSLM inference.
export function rms(samples) {
  if (!samples.length) return 0;
  return Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length);
}

export function noiseThreshold(levels, multiplier = 3.5) {
  if (!levels.length || !levels.every(x => Number.isFinite(x) && x >= 0)) {
    throw new Error("Calibration requires finite nonnegative samples");
  }
  const sorted = [...levels].sort((a, b) => a - b);
  const p90 = sorted[Math.floor((sorted.length - 1) * 0.9)];
  return Math.min(0.8, Math.max(0.015, p90 * multiplier));
}

export class InterruptionDetector {
  constructor(threshold = 0.025, holdMs = 140) {
    if (!(threshold > 0) || holdMs < 0) throw new Error("Invalid threshold or hold duration");
    this.threshold = threshold;
    this.holdMs = holdMs;
    this.reset();
  }
  reset() { this.onset = null; this.triggered = false; }
  update(level, nowMs, speaking) {
    if (!speaking || level < this.threshold) {
      this.reset();
      return null;
    }
    if (this.onset === null) this.onset = nowMs;
    if (!this.triggered && nowMs - this.onset >= this.holdMs) {
      this.triggered = true;
      return { onsetMs: this.onset, detectedMs: nowMs, thresholdHoldMs: nowMs - this.onset };
    }
    return null;
  }
}
