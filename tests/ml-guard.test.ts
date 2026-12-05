import { afterAll, beforeAll, beforeEach, describe, expect, test } from "bun:test";
import { Hono } from "hono";
import { createThreatLogStore, type ThreatLogStore } from "../src/db/threat-log.ts";
import { mlGuard } from "../src/middleware/ml-guard.ts";
import { createOnnxClassifier, type OnnxClassifier } from "../src/ml/classifier.ts";

describe("mlGuard middleware", () => {
  let classifier: OnnxClassifier;
  let threatLog: ThreatLogStore;

  beforeAll(async () => {
    classifier = await createOnnxClassifier({
      defaultModel: "xgb",
      thresholdOverride: null,
      modelsDir: "models",
      featureSpecPath: "config/feature_spec.json",
      manifestPath: "config/model_manifest.json",
      adaptedModelsDir: "models",
      adaptedFeatureSpecPath: "config/adapted/feature_spec.json",
      adaptedManifestPath: "config/adapted/model_manifest.json",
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

  function buildApp(opts?: {
    mode?: "block" | "monitor";
    maxBodyBytes?: number;
    allowHeaderOverrides?: boolean;
  }) {
    const app = new Hono();
    app.use(
      "/api/*",
      mlGuard({
        classifier,
        threatLog,
        mode: opts?.mode ?? "block",
        maxBodyBytes: opts?.maxBodyBytes ?? 1_048_576,
        allowHeaderOverrides: opts?.allowHeaderOverrides ?? true,
      }),
    );
    app.get("/api/search", (c) => c.json({ q: c.req.query("q") ?? "" }));
    app.post("/api/echo", async (c) => {
      const parsed = await c.req.json();
      return c.json({ received: parsed }, 201);
    });
    return app;
  }

  test("blocks SQLi with 403 and logs BLOCKED", async () => {
    const app = buildApp();
    const res = await app.request("/api/search?q=%27%20OR%201%3D1--");
    expect(res.status).toBe(403);
    expect(res.headers.get("X-ML-Decision")).toBe("BLOCKED");
    expect(res.headers.get("X-ML-Model")).toBe("xgb");
    const body = (await res.json()) as { error: string };
    expect(body.error).toBe("blocked_by_ml_guard");
    expect(threatLog.list()[0].action_taken).toBe("BLOCKED");
  });

  test("preserves downstream c.req.json() via raw.clone() on benign POST", async () => {
    const app = buildApp();
    const payload = { name: "budi" };
    const res = await app.request("/api/echo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    expect(res.status).toBe(201);
    expect(await res.json()).toEqual({ received: payload });
    expect(res.headers.get("X-ML-Decision")).toBe("ALLOWED");
  });

  test("monitor mode forwards attacks with WOULD_BLOCK header", async () => {
    const app = buildApp({ mode: "monitor" });
    const res = await app.request("/api/echo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user: { id: 268, search: "<details open ontoggle=alert(1)>" },
        meta: { source: "web-client", locale: "id-ID" },
      }),
    });
    expect(res.status).toBe(201);
    expect(res.headers.get("X-ML-Decision")).toBe("WOULD_BLOCK");
    expect(threatLog.list()[0].action_taken).toBe("WOULD_BLOCK");
  });

  test("slices raw query_string without pre-decoding double-encoded payloads", async () => {
    const app = buildApp();
    const res = await app.request("/api/search?id=1%2527%2520OR%25201%253D1--");
    expect(res.status).toBe(403);
    expect(threatLog.list()[0].query_string).toBe("id=1%2527%2520OR%25201%253D1--");
  });

  test("returns 413 for oversized body with or without Content-Length", async () => {
    const app = buildApp({ maxBodyBytes: 32 });
    const bigBody = JSON.stringify({ data: "a".repeat(64) });
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(bigBody));
        controller.close();
      },
    });
    const resChunked = await app.request(
      new Request("http://localhost/api/echo", {
        method: "POST",
        body: stream,
        duplex: "half",
      } as RequestInit),
    );
    expect(resChunked.status).toBe(413);

    const resHeader = await app.request("/api/echo", {
      method: "POST",
      headers: { "Content-Length": "100", "Content-Type": "application/json" },
      body: bigBody,
    });
    expect(resHeader.status).toBe(413);
  });

  test("cancels oversized chunked stream before buffering trailing chunks", async () => {
    const app = buildApp({ maxBodyBytes: 32 });
    let pulls = 0;
    let canceled = false;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        pulls++;
        if (pulls <= 10) {
          controller.enqueue(new TextEncoder().encode("a".repeat(20)));
        } else {
          controller.close();
        }
      },
      cancel() {
        canceled = true;
      },
    });

    const res = await app.request(
      new Request("http://localhost/api/echo", {
        method: "POST",
        body: stream,
        duplex: "half",
      } as RequestInit),
    );
    expect(res.status).toBe(413);
    expect(canceled).toBe(true);
    expect(pulls).toBeLessThan(10);
  });

  test("handles X-ML-Mode and X-ML-Model overrides and rejects invalid headers with 400", async () => {
    const app = buildApp({ allowHeaderOverrides: true });
    const bad = await app.request("/api/search?q=alice", {
      headers: { "X-ML-Model": "invalid" },
    });
    expect(bad.status).toBe(400);

    const swapped = await app.request("/api/search?q=%27%20OR%201%3D1--", {
      headers: { "X-ML-Model": "rf", "X-ML-Mode": "monitor" },
    });
    expect(swapped.status).toBe(200);
    expect(swapped.headers.get("X-ML-Model")).toBe("rf");
    expect(swapped.headers.get("X-ML-Decision")).toBe("WOULD_BLOCK");

    const lockedApp = buildApp({ mode: "block", allowHeaderOverrides: false });
    const ignored = await lockedApp.request("/api/search?q=%27%20OR%201%3D1--", {
      headers: { "X-ML-Mode": "monitor" },
    });
    expect(ignored.status).toBe(403);
  });

  test("routes X-ML-Model: xgb_adapted to allow benign REST JSON and block script XSS", async () => {
    const app = buildApp();
    const okRes = await app.request("/api/echo", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-ML-Model": "xgb_adapted" },
      body: JSON.stringify({ orderId: "ORD-1", items: [{ sku: "ITEM-38", qty: 2 }] }),
    });
    expect(okRes.status).toBe(201);
    expect(okRes.headers.get("X-ML-Model")).toBe("xgb_adapted");
    expect(okRes.headers.get("X-ML-Decision")).toBe("ALLOWED");

    const badRes = await app.request("/api/echo", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-ML-Model": "xgb_adapted" },
      body: JSON.stringify({ author: "mallory", comment: "<script>alert(1)</script>" }),
    });
    expect(badRes.status).toBe(403);
    expect(badRes.headers.get("X-ML-Model")).toBe("xgb_adapted");
    expect(badRes.headers.get("X-ML-Decision")).toBe("BLOCKED");
  });
});
