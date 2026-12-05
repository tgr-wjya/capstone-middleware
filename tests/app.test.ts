import { afterAll, beforeAll, beforeEach, describe, expect, test } from "bun:test";
import { createApp } from "../src/app.ts";
import { loadConfig, type AppConfig } from "../src/config.ts";
import { createThreatLogStore, type ThreatLogStore } from "../src/db/threat-log.ts";
import { createOnnxClassifier, type OnnxClassifier } from "../src/ml/classifier.ts";

describe("Capstone Middleware App", () => {
  let config: AppConfig;
  let classifier: OnnxClassifier;
  let threatLog: ThreatLogStore;

  beforeAll(async () => {
    config = loadConfig({});
    classifier = await createOnnxClassifier({
      defaultModel: config.defaultModel,
      thresholdOverride: config.thresholdOverride,
      modelsDir: config.modelsDir,
      featureSpecPath: config.featureSpecPath,
      manifestPath: config.manifestPath,
      adaptedModelsDir: config.adaptedModelsDir,
      adaptedFeatureSpecPath: config.adaptedFeatureSpecPath,
      adaptedManifestPath: config.adaptedManifestPath,
    });
  });

  beforeEach(() => {
    threatLog?.close();
    threatLog = createThreatLogStore(":memory:");
  });

  afterAll(async () => {
    threatLog?.close();
    await classifier.close();
  });

  test("serves health and admin endpoints outside mlGuard", async () => {
    const app = createApp({ config, classifier, threatLog });
    const health = await app.request("/health");
    expect(health.status).toBe(200);
    expect(((await health.json()) as { status: string }).status).toBe("ok");

    const metrics = await app.request("/admin/metrics");
    expect(metrics.status).toBe(200);
    expect(((await metrics.json()) as { total: number }).total).toBe(0);

    const adminNotBlocked = await app.request("/admin/threats?q=%27%20OR%201%3D1--");
    expect(adminNotBlocked.status).toBe(200);
    expect(adminNotBlocked.headers.get("X-ML-Decision")).toBeNull();
  });

  test("routes typed /api/* endpoints and /api/v1/* pass-through, then aggregates /admin/metrics", async () => {
    const app = createApp({ config, classifier, threatLog });

    const orderOk = await app.request("/api/orders", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-ML-Mode": "monitor" },
      body: JSON.stringify({ orderId: "ORD-1", items: [{ sku: "A1", qty: 2 }] }),
    });
    expect(orderOk.status).toBe(201);

    const v1Blocked = await app.request("/api/v1/comments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filters: [{ field: "email", value: "' OR '1'='1" }] }),
    });
    expect(v1Blocked.status).toBe(403);

    const searchAllowed = await app.request("/api/users/search?q=alice");
    expect(searchAllowed.status).toBe(200);
    expect(searchAllowed.headers.get("X-ML-Decision")).toBe("ALLOWED");

    const v1PassThrough = await app.request("/api/v1/products?q=alice", {
      headers: { "X-ML-Mode": "monitor" },
    });
    expect(v1PassThrough.status).toBe(200);

    const metricsRes = await app.request("/admin/metrics");
    const metrics = (await metricsRes.json()) as { total: number; blocked: number; allowed: number };
    expect(metrics.total).toBe(4);
    expect(metrics.blocked).toBe(1);

    const cleared = await app.request("/admin/threats", { method: "DELETE" });
    expect(cleared.status).toBe(200);
    expect(((await cleared.json()) as { deleted: number }).deleted).toBe(4);
  });

  test("supports adapted models in /admin/metrics and /admin/threats filters", async () => {
    const app = createApp({ config, classifier, threatLog });
    const res = await app.request("/api/orders", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-ML-Model": "xgb_adapted" },
      body: JSON.stringify({ orderId: "ORD-2", items: [{ sku: "ITEM-38", qty: 2 }] }),
    });
    expect(res.status).toBe(201);

    const metricsRes = await app.request("/admin/metrics?model=xgb_adapted");
    expect(metricsRes.status).toBe(200);
    expect(((await metricsRes.json()) as { total: number }).total).toBe(1);

    const threatsRes = await app.request("/admin/threats?model=xgb_adapted");
    expect(threatsRes.status).toBe(200);
    expect(((await threatsRes.json()) as { count: number }).count).toBe(1);
  });
});
