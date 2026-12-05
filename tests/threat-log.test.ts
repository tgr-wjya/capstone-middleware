import { afterEach, describe, expect, test } from "bun:test";
import { createThreatLogStore, type ThreatLogStore } from "../src/db/threat-log.ts";

describe("ThreatLogStore", () => {
  let store: ThreatLogStore;

  afterEach(() => {
    store?.close();
  });

  test("returns zeroed metrics on empty database without NaN", () => {
    store = createThreatLogStore(":memory:");
    expect(store.metrics()).toEqual({
      total: 0,
      blocked: 0,
      wouldBlock: 0,
      allowed: 0,
      blockRate: 0,
      latencyMs: { mean: 0, p50: 0, p95: 0, p99: 0 },
    });
    expect(store.list()).toEqual([]);
  });

  test("inserts, truncates previews to 512 chars, filters, and computes percentiles", () => {
    store = createThreatLogStore(":memory:");
    const longText = "x".repeat(700);
    store.insert({
      id: "1",
      createdAt: "2026-12-05T00:00:01.000Z",
      method: "POST",
      path: "/api/orders",
      queryString: longText,
      bodyPreview: longText,
      model: "xgb",
      score: 0.91,
      threshold: 0.385068,
      mode: "block",
      decision: "ATTACK",
      actionTaken: "BLOCKED",
      extractMs: 0.1,
      inferMs: 0.2,
      totalMs: 0.3,
      statusCode: 403,
    });
    store.insert({
      id: "2",
      createdAt: "2026-12-05T00:00:02.000Z",
      method: "GET",
      path: "/api/users/search",
      queryString: "q=alice",
      bodyPreview: "",
      model: "xgb",
      score: 0.05,
      threshold: 0.385068,
      mode: "block",
      decision: "BENIGN",
      actionTaken: "ALLOWED",
      extractMs: 0.05,
      inferMs: 0.05,
      totalMs: 0.1,
      statusCode: 200,
    });
    store.insert({
      id: "3",
      createdAt: "2026-12-05T00:00:03.000Z",
      method: "POST",
      path: "/api/comments",
      queryString: "",
      bodyPreview: "<svg onload=alert(1)>",
      model: "mlp",
      score: 0.88,
      threshold: 0.755593,
      mode: "monitor",
      decision: "ATTACK",
      actionTaken: "WOULD_BLOCK",
      extractMs: 0.2,
      inferMs: 0.3,
      totalMs: 0.5,
      statusCode: 201,
    });

    const all = store.list({ limit: 10 });
    expect(all.map((r) => r.id)).toEqual(["3", "2", "1"]);
    expect(all[2].query_string.length).toBe(512);
    expect(all[2].body_preview.length).toBe(512);

    expect(store.list({ action: "BLOCKED" }).map((r) => r.id)).toEqual(["1"]);
    expect(store.list({ model: "xgb" }).map((r) => r.id)).toEqual(["2", "1"]);

    const xgbMetrics = store.metrics("xgb");
    expect(xgbMetrics.total).toBe(2);
    expect(xgbMetrics.blocked).toBe(1);
    expect(xgbMetrics.allowed).toBe(1);
    expect(xgbMetrics.blockRate).toBe(0.5);
    expect(xgbMetrics.latencyMs.mean).toBeCloseTo(0.2, 6);
    expect(xgbMetrics.latencyMs.p95).toBeCloseTo(0.3, 6);

    expect(store.clear()).toBe(3);
    expect(store.metrics().total).toBe(0);
  });

  test("breaks ties on identical created_at in reverse insertion order", () => {
    store = createThreatLogStore(":memory:");
    const sameTs = "2026-12-05T12:00:00.000Z";
    for (const id of ["t1", "t2", "t3"]) {
      store.insert({
        id,
        createdAt: sameTs,
        method: "GET",
        path: "/api/users/search",
        queryString: "q=alice",
        bodyPreview: "",
        model: "xgb",
        score: 0.1,
        threshold: 0.385068,
        mode: "block",
        decision: "BENIGN",
        actionTaken: "ALLOWED",
        extractMs: 0.1,
        inferMs: 0.1,
        totalMs: 0.2,
        statusCode: 200,
      });
    }
    expect(store.list({ limit: 3 }).map((r) => r.id)).toEqual(["t3", "t2", "t1"]);
  });
});
