# Capstone Middleware MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone Bun + Hono MVP HTTP middleware in `capstone-middleware/` that runs the exported ONNX SQLi/XSS models (`rf.onnx`, `xgb.onnx`, `mlp.onnx`) from `handoff-member-c.zip` inline on `/api/*`, persists verdicts and sub-millisecond latency metrics to `bun:sqlite`, exposes `/api/*` demo + `/admin/*` observability routes, and includes a live HTTP replay script.

**Architecture:** A single-process Bun + Hono server isolates `mlGuard()` as a reusable middleware module mounted on `/api/*`. On each request, `mlGuard` clones the raw request stream (`c.req.raw.clone().text()`), slices the un-decoded `query_string`, runs 1,008-dim feature extraction plus `onnxruntime-node` CPU inference via `OnnxClassifier`, logs the result into `bun:sqlite` WAL storage, and either returns HTTP `403` (`block` mode) or forwards with `X-ML-*` headers (`monitor` mode).

**Tech Stack:** Bun `1.4.4+`, TypeScript, `hono`, `onnxruntime-node`, `zod`, `bun:sqlite`, `bun:test`.

**Spec:** `capstone-middleware/docs/superpowers/specs/2026-12-05-capstone-middleware-mvp-design.md`

## Global Constraints

- All code, models, config, and SQLite databases stay inside `capstone-middleware/` with its own standalone `git` repo; academic `.docx`/`.pdf` files in parent `Proposal Seminar/` are never tracked or modified.
- `models/{rf,xgb,mlp}.onnx`, `config/feature_spec.json`, `config/model_manifest.json`, and `src/ml/features.ts` are copied verbatim from `../handoff-member-c.zip` without altering model weights or feature math.
- `mlGuard` inspects only `/api/*`; `/health` and `/admin/*` bypass ML filtering.
- Body inspection enforces `maxBodyBytes = 1_048_576` (1 MiB) and reads via `c.req.raw.clone().text()` so downstream handlers can still call `c.req.json()`.
- Per-request header overrides (`X-ML-Mode`, `X-ML-Model`) are honored only when `allowHeaderOverrides` is `true`; invalid values return HTTP `400`.
- All three preloaded ONNX sessions (`rf`, `xgb`, `mlp`) stay under ~120 MB RSS total (safe for 8 GB host memory).

## Review Focus

- Downstream body stream consumption: reading `c.req.text()` directly inside middleware exhausts the body stream and breaks downstream `c.req.json()`; `mlGuard` must read `await c.req.raw.clone().text()` (pinned in Task 4).
- Double URL-decoding of `query_string`: reading `c.req.query()` before `extractFeatures()` would pre-decode `%2527` before `safeUrlDecode(..., 2)`; `mlGuard` must slice raw `c.req.url` after `?` (pinned in Task 4).
- Oversized bodies without `Content-Length`: chunked/streamed bodies exceeding `maxBodyBytes` must still return HTTP `413` after measuring `Buffer.byteLength(body, "utf8")` (pinned in Task 4).
- Invalid or disabled `X-ML-*` override headers: invalid header values must return HTTP `400` instead of silently falling back, and `allowHeaderOverrides: false` must ignore them (pinned in Task 4).
- Empty DB and truncation edge cases in `bun:sqlite`: `/admin/metrics` with zero rows must return all zeros without `NaN`, and `body_preview` / `query_string` longer than 512 chars must truncate cleanly (pinned in Task 3).

---

### Task 1: Project Scaffold, Git Init, Handoff Artifacts & Typed Config

**Files:**
- Create: `capstone-middleware/.gitignore`
- Create: `capstone-middleware/package.json`
- Create: `capstone-middleware/tsconfig.json`
- Create: `capstone-middleware/models/rf.onnx` (from `../handoff-member-c.zip`)
- Create: `capstone-middleware/models/xgb.onnx` (from `../handoff-member-c.zip`)
- Create: `capstone-middleware/models/mlp.onnx` (from `../handoff-member-c.zip`)
- Create: `capstone-middleware/config/feature_spec.json` (from `../handoff-member-c.zip`)
- Create: `capstone-middleware/config/model_manifest.json` (from `../handoff-member-c.zip`)
- Create: `capstone-middleware/src/ml/features.ts` (from `../handoff-member-c.zip`)
- Create: `capstone-middleware/src/config.ts`
- Test: `capstone-middleware/tests/config.test.ts`

**Interfaces:**
- Produces:
  - `export type ModelName = "rf" | "xgb" | "mlp";`
  - `export type GuardMode = "block" | "monitor";`
  - `export interface AppConfig { port: number; defaultModel: ModelName; mode: GuardMode; thresholdOverride: number | null; maxBodyBytes: number; allowHeaderOverrides: boolean; dbPath: string; modelsDir: string; featureSpecPath: string; manifestPath: string; }`
  - `export function loadConfig(env?: Record<string, string | undefined>): AppConfig`

- [ ] **Step 1: Write the failing config test**

```ts
// tests/config.test.ts
import { describe, expect, test } from "bun:test";
import { loadConfig } from "../src/config.ts";

describe("loadConfig", () => {
  test("returns sensible defaults when env is empty", () => {
    const cfg = loadConfig({});
    expect(cfg.port).toBe(3000);
    expect(cfg.defaultModel).toBe("xgb");
    expect(cfg.mode).toBe("block");
    expect(cfg.thresholdOverride).toBeNull();
    expect(cfg.maxBodyBytes).toBe(1_048_576);
    expect(cfg.allowHeaderOverrides).toBe(true);
    expect(cfg.dbPath).toBe("data/threats.db");
  });

  test("parses overrides and rejects invalid model or mode", () => {
    const cfg = loadConfig({
      PORT: "4100",
      ML_MODEL: "mlp",
      ML_MODE: "monitor",
      ML_THRESHOLD: "0.6",
      ML_MAX_BODY_BYTES: "2048",
      ML_ALLOW_HEADER_OVERRIDES: "false",
    });
    expect(cfg.port).toBe(4100);
    expect(cfg.defaultModel).toBe("mlp");
    expect(cfg.mode).toBe("monitor");
    expect(cfg.thresholdOverride).toBe(0.6);
    expect(cfg.maxBodyBytes).toBe(2048);
    expect(cfg.allowHeaderOverrides).toBe(false);

    expect(() => loadConfig({ ML_MODEL: "svm" })).toThrow();
    expect(() => loadConfig({ ML_MODE: "drop" })).toThrow();
    expect(() => loadConfig({ ML_THRESHOLD: "1.5" })).toThrow();
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `bun test tests/config.test.ts` (from `capstone-middleware/`)
Expected: FAIL with module not found (`../src/config.ts`).

- [ ] **Step 3: Initialize git repo, extract handoff artifacts, install dependencies, and write `src/config.ts`**

1. Run `git init` inside `capstone-middleware/`.
2. Create `.gitignore`:
   `node_modules/`, `data/*.db*`, `.env`, `*.log`.
3. Create `package.json` with:
   - `"name": "capstone-middleware"`, `"private": true`, `"type": "module"`
   - `"scripts"`: `"dev": "bun run --watch src/index.ts"`, `"start": "bun run src/index.ts"`, `"test": "bun test"`, `"typecheck": "tsc --noEmit"`, `"replay": "bun run scripts/replay.ts"`
   - `"dependencies"`: `"hono": "^4.6.0"`, `"onnxruntime-node": "^1.20.1"`, `"zod": "^3.23.8"`
   - `"devDependencies"`: `"@types/bun": "latest"`, `"typescript": "^5.7.0"`
4. Create `tsconfig.json` (`strict: true`, `target: "ES2022"`, `module: "ESNext"`, `moduleResolution: "bundler"`, `noEmit: true`, `allowImportingTsExtensions: true`, `types: ["bun"]`).
5. Extract `../handoff-member-c.zip`:
   - `models/{rf,xgb,mlp}.onnx` -> `capstone-middleware/models/`
   - `feature_spec.json`, `model_manifest.json` -> `capstone-middleware/config/`
   - `features.ts` -> `capstone-middleware/src/ml/features.ts`
6. Run `bun install` inside `capstone-middleware/`.
7. Implement `loadConfig(env = process.env): AppConfig` in `src/config.ts` validating `PORT` (positive integer), `ML_MODEL` (`"rf" | "xgb" | "mlp"`), `ML_MODE` (`"block" | "monitor"`), `ML_THRESHOLD` (`0..1` inclusive when set), `ML_MAX_BODY_BYTES` (positive integer), and `ML_ALLOW_HEADER_OVERRIDES` (`"true" | "false"`).

- [ ] **Step 4: Run test and typecheck to verify they pass**

Run: `bun test tests/config.test.ts; bunx tsc --noEmit`
Expected: 2 passing tests, 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add .gitignore package.json tsconfig.json bun.lock models config src/ml/features.ts src/config.ts tests/config.test.ts docs/
git commit -m "chore: scaffold capstone-middleware with handoff artifacts and config"
```

---

### Task 2: ONNX Classifier Service (`src/ml/classifier.ts`)

**Files:**
- Create: `capstone-middleware/src/ml/classifier.ts`
- Test: `capstone-middleware/tests/classifier.test.ts`

**Interfaces:**
- Consumes: `ModelName` (`src/config.ts`), `loadFeatureSpec`, `extractFeatures`, `HttpRequestInput` (`src/ml/features.ts`), `config/feature_spec.json`, `config/model_manifest.json`, `models/{rf,xgb,mlp}.onnx`.
- Produces:
  - `export interface ClassificationResult { model: ModelName; score: number; threshold: number; decision: "ATTACK" | "BENIGN"; extractMs: number; inferMs: number; totalMs: number; }`
  - `export interface OnnxClassifier { defaultModel(): ModelName; loadedModels(): ModelName[]; thresholdFor(model: ModelName): number; classifyRequest(input: HttpRequestInput, options?: { model?: ModelName; threshold?: number }): Promise<ClassificationResult>; close(): Promise<void>; }`
  - `export async function createOnnxClassifier(options: { defaultModel: ModelName; thresholdOverride: number | null; modelsDir: string; featureSpecPath: string; manifestPath: string; preloadModels?: ModelName[]; }): Promise<OnnxClassifier>`

- [ ] **Step 1: Write the failing classifier test**

```ts
// tests/classifier.test.ts
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { createOnnxClassifier, type OnnxClassifier } from "../src/ml/classifier.ts";

describe("OnnxClassifier", () => {
  let classifier: OnnxClassifier;

  beforeAll(async () => {
    classifier = await createOnnxClassifier({
      defaultModel: "xgb",
      thresholdOverride: null,
      modelsDir: "models",
      featureSpecPath: "config/feature_spec.json",
      manifestPath: "config/model_manifest.json",
    });
  });

  afterAll(async () => {
    await classifier.close();
  });

  test("loads all three models with manifest calibrated thresholds", () => {
    expect(classifier.defaultModel()).toBe("xgb");
    expect(classifier.loadedModels().sort()).toEqual(["mlp", "rf", "xgb"]);
    expect(classifier.thresholdFor("rf")).toBeCloseTo(0.47206, 5);
    expect(classifier.thresholdFor("xgb")).toBeCloseTo(0.385068, 6);
    expect(classifier.thresholdFor("mlp")).toBeCloseTo(0.755593, 6);
  });

  test("flags SQLi and XSS attacks across models with valid timings", async () => {
    const sqli = await classifier.classifyRequest({
      method: "GET",
      path: "/api/users/search",
      query_string: "q=%27%20OR%201%3D1--",
      body: "",
    });
    expect(sqli.model).toBe("xgb");
    expect(sqli.score).toBeGreaterThanOrEqual(sqli.threshold);
    expect(sqli.decision).toBe("ATTACK");
    expect(sqli.extractMs).toBeGreaterThanOrEqual(0);
    expect(sqli.inferMs).toBeGreaterThanOrEqual(0);
    expect(sqli.totalMs).toBeCloseTo(sqli.extractMs + sqli.inferMs, 6);

    const xss = await classifier.classifyRequest(
      {
        method: "POST",
        path: "/api/comments",
        query_string: "",
        body: JSON.stringify({ author: "a", comment: "<script>alert(1)</script>" }),
      },
      { model: "mlp" },
    );
    expect(xss.model).toBe("mlp");
    expect(xss.score).toBeGreaterThanOrEqual(xss.threshold);
    expect(xss.decision).toBe("ATTACK");
  });

  test("classifies simple benign query as BENIGN", async () => {
    const benign = await classifier.classifyRequest({
      method: "GET",
      path: "/api/users/search",
      query_string: "q=alice",
      body: "",
    });
    expect(benign.score).toBeGreaterThanOrEqual(0);
    expect(benign.score).toBeLessThanOrEqual(1);
    expect(benign.decision).toBe("BENIGN");
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `bun test tests/classifier.test.ts`
Expected: FAIL with module not found (`../src/ml/classifier.ts`).

- [ ] **Step 3: Implement `createOnnxClassifier` in `src/ml/classifier.ts`**

Load `feature_spec.json` via `loadFeatureSpec`, parse `model_manifest.json` (`models[name].calibrated_threshold_fpr_1pct`), create CPU `ort.InferenceSession` instances for `preloadModels ?? ["rf", "xgb", "mlp"]`, validate requested `model` is loaded, run `extractFeatures` + `session.run({ features })`, read `Number(outputs.probabilities.data[1])`, and release sessions in `close()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `bun test tests/classifier.test.ts; bunx tsc --noEmit`
Expected: 3 passing tests, 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add src/ml/classifier.ts tests/classifier.test.ts
git commit -m "feat: add ONNX classifier service for rf, xgb, and mlp"
```

---

### Task 3: SQLite Threat Log Store (`src/db/threat-log.ts`)

**Files:**
- Create: `capstone-middleware/src/db/threat-log.ts`
- Test: `capstone-middleware/tests/threat-log.test.ts`

**Interfaces:**
- Consumes: `ModelName`, `GuardMode` (`src/config.ts`).
- Produces:
  - `export type ThreatDecision = "ATTACK" | "BENIGN";`
  - `export type ActionTaken = "BLOCKED" | "WOULD_BLOCK" | "ALLOWED";`
  - `export interface NewThreatLogInput { id: string; createdAt?: string; method: string; path: string; queryString: string; bodyPreview: string; model: ModelName; score: number; threshold: number; mode: GuardMode; decision: ThreatDecision; actionTaken: ActionTaken; extractMs: number; inferMs: number; totalMs: number; statusCode: number; }`
  - `export interface ThreatLogRecord { id: string; created_at: string; method: string; path: string; query_string: string; body_preview: string; model: ModelName; score: number; threshold: number; mode: GuardMode; decision: ThreatDecision; action_taken: ActionTaken; extract_ms: number; infer_ms: number; total_ms: number; status_code: number; }`
  - `export interface ThreatMetrics { total: number; blocked: number; wouldBlock: number; allowed: number; blockRate: number; latencyMs: { mean: number; p50: number; p95: number; p99: number }; }`
  - `export interface ThreatLogStore { insert(entry: NewThreatLogInput): void; list(options?: { limit?: number; action?: ActionTaken; model?: ModelName }): ThreatLogRecord[]; metrics(model?: ModelName): ThreatMetrics; clear(): number; close(): void; }`
  - `export function createThreatLogStore(dbPath: string): ThreatLogStore`

- [ ] **Step 1: Write the failing threat-log test**

```ts
// tests/threat-log.test.ts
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
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `bun test tests/threat-log.test.ts`
Expected: FAIL with module not found (`../src/db/threat-log.ts`).

- [ ] **Step 3: Implement `createThreatLogStore` in `src/db/threat-log.ts`**

Ensure parent directory exists when `dbPath !== ":memory:"`, open `Database(dbPath)`, enable `WAL` and `synchronous = NORMAL`, run `CREATE TABLE IF NOT EXISTS threat_logs (...)` + indexes, clamp `limit` to `1..500`, truncate `queryString` and `bodyPreview` to 512 chars on insert, and compute exact `mean`, `p50`, `p95`, `p99` over sorted `total_ms` values (`sorted[Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length))]`).

- [ ] **Step 4: Run test to verify it passes**

Run: `bun test tests/threat-log.test.ts; bunx tsc --noEmit`
Expected: 2 passing tests, 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add src/db/threat-log.ts tests/threat-log.test.ts
git commit -m "feat: add bun:sqlite threat log store and latency metrics"
```

---

### Task 4: Inline Hono Middleware (`src/middleware/ml-guard.ts`)

**Files:**
- Create: `capstone-middleware/src/middleware/ml-guard.ts`
- Test: `capstone-middleware/tests/ml-guard.test.ts`

**Interfaces:**
- Consumes: `ModelName`, `GuardMode` (`src/config.ts`), `OnnxClassifier` (`src/ml/classifier.ts`), `ThreatLogStore` (`src/db/threat-log.ts`).
- Produces:
  - `export interface MlGuardOptions { classifier: OnnxClassifier; threatLog: ThreatLogStore; mode: GuardMode; maxBodyBytes: number; allowHeaderOverrides: boolean; }`
  - `export function mlGuard(options: MlGuardOptions): MiddlewareHandler`

- [ ] **Step 1: Write the failing middleware tests**

```ts
// tests/ml-guard.test.ts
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

  function buildApp(opts?: { mode?: "block" | "monitor"; maxBodyBytes?: number; allowHeaderOverrides?: boolean }) {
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
    const body = await res.json();
    expect(body.error).toBe("blocked_by_ml_guard");
    expect(threatLog.list()[0].action_taken).toBe("BLOCKED");
  });

  test("preserves downstream c.req.json() via raw.clone() on benign POST", async () => {
    const app = buildApp();
    const payload = { user: "alice", note: "hello" };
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
      body: JSON.stringify({ text: "<script>alert(1)</script>" }),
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
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `bun test tests/ml-guard.test.ts`
Expected: FAIL with module not found (`../src/middleware/ml-guard.ts`).

- [ ] **Step 3: Implement `mlGuard` in `src/middleware/ml-guard.ts`**

Follow the exact flow in Spec Section 4:
- Extract raw query string from `c.req.url` (`const qIdx = c.req.url.indexOf("?"); const query_string = qIdx === -1 ? "" : c.req.url.slice(qIdx + 1);`).
- Check `Content-Length` if method is `POST`/`PUT`/`PATCH`/`DELETE`, read `await c.req.raw.clone().text()`, enforce `Buffer.byteLength(body, "utf8") <= maxBodyBytes` (returning `413` on violation).
- Validate `X-ML-Mode` and `X-ML-Model` when `allowHeaderOverrides` is `true` (returning `400` `{ error: "invalid_ml_override_header" }` on invalid values).
- Run `classifier.classifyRequest({ method, path, query_string, body }, { model })`.
- Set `X-ML-Model`, `X-ML-Score`, `X-ML-Threshold`, `X-ML-Decision`, `X-ML-Latency-Ms`.
- Block with `403` in `block` mode on `ATTACK`, or call `await next()` in `monitor` / `BENIGN`, inserting the record into `threatLog`.

- [ ] **Step 4: Run test to verify it passes**

Run: `bun test tests/ml-guard.test.ts; bunx tsc --noEmit`
Expected: 6 passing tests, 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add src/middleware/ml-guard.ts tests/ml-guard.test.ts
git commit -m "feat: add mlGuard Hono middleware with stream cloning and mode overrides"
```

---

### Task 5: Demo Routes, Admin Routes, App Factory & Server Entrypoint

**Files:**
- Create: `capstone-middleware/src/routes/demo.ts`
- Create: `capstone-middleware/src/routes/admin.ts`
- Create: `capstone-middleware/src/app.ts`
- Create: `capstone-middleware/src/index.ts`
- Test: `capstone-middleware/tests/app.test.ts`

**Interfaces:**
- Consumes: `AppConfig` (`src/config.ts`), `OnnxClassifier` (`src/ml/classifier.ts`), `ThreatLogStore` (`src/db/threat-log.ts`), `mlGuard` (`src/middleware/ml-guard.ts`).
- Produces:
  - `export function createDemoRoutes(): Hono`
  - `export function createAdminRoutes(deps: { config: AppConfig; classifier: OnnxClassifier; threatLog: ThreatLogStore }): Hono`
  - `export function createApp(deps: { config: AppConfig; classifier: OnnxClassifier; threatLog: ThreatLogStore }): Hono`

- [ ] **Step 1: Write the failing end-to-end app test**

```ts
// tests/app.test.ts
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
    expect((await health.json()).status).toBe("ok");

    const metrics = await app.request("/admin/metrics");
    expect(metrics.status).toBe(200);
    expect((await metrics.json()).total).toBe(0);
  });

  test("routes typed /api/* endpoints and /api/v1/* pass-through, then aggregates /admin/metrics", async () => {
    const app = createApp({ config, classifier, threatLog });

    const orderOk = await app.request("/api/orders", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ orderId: "ORD-1", items: [{ sku: "A1", qty: 2 }] }),
    });
    expect(orderOk.status).toBe(201);

    const v1Blocked = await app.request("/api/v1/comments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filters: [{ field: "email", value: "' OR '1'='1" }] }),
    });
    expect(v1Blocked.status).toBe(403);

    const v1Allowed = await app.request("/api/v1/products?category=electronics&q=laptop");
    expect(v1Allowed.status).toBe(200);

    const metricsRes = await app.request("/admin/metrics");
    const metrics = await metricsRes.json();
    expect(metrics.total).toBe(3);
    expect(metrics.blocked).toBe(1);

    const cleared = await app.request("/admin/threats", { method: "DELETE" });
    expect(cleared.status).toBe(200);
    expect((await cleared.json()).deleted).toBe(3);
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `bun test tests/app.test.ts`
Expected: FAIL with module not found (`../src/app.ts`).

- [ ] **Step 3: Implement `demo.ts`, `admin.ts`, `app.ts`, and `index.ts`**

- `src/routes/demo.ts`:
  - `GET /users/search`: filters static array of 5 users by `q` (in-memory only).
  - `POST /auth/login`: Zod-validates `{ username: z.string().min(1), password: z.string().min(1) }`, returns `200` or `400`.
  - `POST /orders`: Zod-validates `{ orderId: z.string().min(1), items: z.array(z.object({ sku: z.string(), qty: z.number().int().positive() })).min(1), shippingNote: z.string().optional() }`, returns `201` or `400`.
  - `POST /comments`: Zod-validates `{ author: z.string().min(1), comment: z.string().min(1) }`, returns `201` or `400`.
  - `ALL /v1/*`: safely reads body if JSON-like and returns `200` `{ ok: true, method, path, query, bodyParsed }`.
- `src/routes/admin.ts`:
  - `GET /health`, `GET /admin/threats`, `GET /admin/metrics`, `DELETE /admin/threats`.
- `src/app.ts`:
  - Mounts `createAdminRoutes(...)` at `/`, mounts `mlGuard(...)` on `/api/*`, and mounts `createDemoRoutes()` at `/api`.
- `src/index.ts`:
  - Loads `loadConfig()`, initializes `createOnnxClassifier(...)` and `createThreatLogStore(config.dbPath)`, starts `Bun.serve({ port: config.port, fetch: app.fetch })`, and handles `SIGINT` / `SIGTERM` to close SQLite and ONNX sessions cleanly.

- [ ] **Step 4: Run full test suite and typecheck**

Run: `bun test; bunx tsc --noEmit`
Expected: All unit/integration tests pass, 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add src/routes/demo.ts src/routes/admin.ts src/app.ts src/index.ts tests/app.test.ts
git commit -m "feat: add demo/admin routes, Hono app factory, and Bun server"
```

---

### Task 6: Live Replay Harness & Documentation (`scripts/replay.ts`, `README.md`)

**Files:**
- Create: `capstone-middleware/scripts/replay.ts`
- Create: `capstone-middleware/README.md`
- Test: `capstone-middleware/tests/replay.test.ts`

**Interfaces:**
- Produces:
  - `export interface EvalOutcome { expectedLabel: 0 | 1; predictedAttack: boolean; roundTripMs: number; }`
  - `export interface ConfusionReport { total: number; tp: number; fp: number; tn: number; fn: number; accuracy: number; precision: number; recall: number; f1: number; fpr: number; p50Ms: number; p95Ms: number; p99Ms: number; }`
  - `export function computeConfusionReport(outcomes: EvalOutcome[]): ConfusionReport`

- [ ] **Step 1: Write the failing replay metric calculation test**

```ts
// tests/replay.test.ts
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `bun test tests/replay.test.ts`
Expected: FAIL with module not found (`../scripts/replay.ts`).

- [ ] **Step 3: Implement `scripts/replay.ts` and `README.md`**

- `scripts/replay.ts`:
  - Export `computeConfusionReport` (and guard CLI `main()` behind `if (import.meta.main)` so importing it in tests does not execute HTTP calls).
  - Support CLI flags: `--url` (default `http://localhost:3000`), `--model` (`xgb|rf|mlp`), `--mode` (`block|monitor`), `--suite` (`builtin|rest-eval`, default `builtin`), `--reset`.
  - Send `X-ML-Model` and `X-ML-Mode` headers on each request when `--model` or `--mode` is passed; treat `res.status === 403 || res.headers.get("X-ML-Decision") === "WOULD_BLOCK"` as `predictedAttack = true`.
  - For `rest-eval`, read `../capstone-ml/data/rest_eval/rest_api_eval.jsonl` and dispatch to `${url}${row.path}${row.query_string ? "?" + row.query_string : ""}`.
  - Print per-case table (`builtin`) or confusion report (`rest-eval`) plus `GET /admin/metrics`.
- `README.md`:
  - Follow repository documentation standard: zero emojis, zero marketing buzzwords, sections `# capstone-middleware`, `## what it does`, `## setup`, `## usage`, `## test`, `## stack`, `## find me`, ending with `---\n\nmade with ◉‿◉`. Include quick-reference commands for Anggota C (`bun run dev`, `bun run replay --suite builtin`, `bun run replay --suite rest-eval --mode monitor`).

- [ ] **Step 4: Run full test suite, typecheck, and live server smoke check**

1. Run: `bun test; bunx tsc --noEmit`
   Expected: All tests pass, 0 TypeScript errors.
2. Live server smoke check (start `bun run start` in background, run `bun run replay --suite builtin --reset` and `bun run replay --suite rest-eval --model xgb --mode monitor --reset`, verify `200`/`403` responses and `/admin/metrics`, then stop the server).

- [ ] **Step 5: Commit**

```bash
git add scripts/replay.ts tests/replay.test.ts README.md
git commit -m "feat: add live HTTP replay harness and documentation"
```
