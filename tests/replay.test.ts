import { describe, expect, test } from "bun:test";
import { computeConfusionReport, extractReplayVerdict } from "../scripts/replay.ts";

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

describe("extractReplayVerdict", () => {
  test("throws when X-ML-Decision is missing or X-ML-Model mismatches", () => {
    const missingHeaderRes = new Response("not found", { status: 404 });
    expect(() => extractReplayVerdict(missingHeaderRes)).toThrow(/X-ML-Decision/);

    const mismatchedModelRes = new Response("ok", {
      status: 200,
      headers: {
        "X-ML-Decision": "ALLOWED",
        "X-ML-Model": "xgb",
      },
    });
    expect(() => extractReplayVerdict(mismatchedModelRes, "rf")).toThrow(/X-ML-Model/);

    const validRes = new Response("blocked", {
      status: 403,
      headers: {
        "X-ML-Decision": "BLOCKED",
        "X-ML-Model": "rf",
        "X-ML-Score": "0.900000",
        "X-ML-Latency-Ms": "0.3500",
      },
    });
    expect(extractReplayVerdict(validRes, "rf")).toEqual({
      predictedAttack: true,
      mlDecision: "BLOCKED",
      mlScore: "0.900000",
      mlLatency: "0.3500",
    });
  });
});
