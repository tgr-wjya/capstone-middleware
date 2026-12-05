import { describe, expect, test } from "bun:test";
import { computeConfusionReport } from "../scripts/replay.ts";

describe("computeConfusionReport", () => {
  test("computes confusion counts, classification metrics, and latency percentiles", () => {
    const report = computeConfusionReport([
      { expectedLabel: 1, predictedAttack: true, roundTripMs: 1.0 },
      { expectedLabel: 1, predictedAttack: false, roundTripMs: 2.0 },
      { expectedLabel: 0, predictedAttack: true, roundTripMs: 3.0 },
      { expectedLabel: 0, predictedAttack: false, roundTripMs: 4.0 },
    ]);
    expect(report.total).toBe(4);
    expect(report.tp).toBe(1);
    expect(report.fn).toBe(1);
    expect(report.fp).toBe(1);
    expect(report.tn).toBe(1);
    expect(report.accuracy).toBe(0.5);
    expect(report.precision).toBe(0.5);
    expect(report.recall).toBe(0.5);
    expect(report.f1).toBe(0.5);
    expect(report.fpr).toBe(0.5);
    expect(report.p50Ms).toBeGreaterThanOrEqual(2.0);
  });
});
