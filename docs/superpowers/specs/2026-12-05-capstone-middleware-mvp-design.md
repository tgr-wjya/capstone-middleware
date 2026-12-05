# Capstone Middleware MVP Design Specification (Anggota C Reference)

**Date:** 2026-12-05
**Owner:** Tegar Wijaya Kusuma (Anggota B, reference implementation for Anggota C)
**Scope:** Standalone Bun + Hono HTTP middleware integrating the exported ONNX SQLi/XSS classifiers, SQLite threat logging, built-in demo REST routes, observability endpoints, and a live HTTP replay harness.

---

## 1. Goal and Non-Goals

### Goal
Deliver a self-contained, runnable Bun + Hono MVP repository in `capstone-middleware/` that mounts the trained ONNX models (`rf.onnx`, `xgb.onnx`, `mlp.onnx`) from `handoff-member-c.zip` as inline request-filtering middleware (`mlGuard`), records every verdict and millisecond latency measurement to `bun:sqlite`, exposes built-in `/api/*` demo routes and `/admin/*` observability endpoints, and verifies live HTTP blocking, false-positive behavior, and end-to-end latency via a replay script.

### Explicit Non-Goals (Deferred Post-MVP)
- Browser/React administrative dashboard UI (JSON `/admin/*` API suffices for MVP)
- External reverse-proxy forwarding to a separate Anggota A server process (can be added later by swapping demo routes for a proxy handler)
- PostgreSQL / Docker Compose persistence (`bun:sqlite` provides zero-setup local persistence)
- Re-training or modifying the ONNX models (models and `features.ts` are consumed unchanged from `handoff-member-c.zip`)

---

## 2. Repository Layout and Dependencies

`capstone-middleware/` lives as a standalone directory and Git repository alongside `capstone-ml/` under `Proposal Seminar/`, keeping all code isolated from parent academic `.docx`/`.pdf` deliverables.

```text
capstone-middleware/
├── .gitignore                  # excludes node_modules/, data/*.db*, .env
├── package.json                # hono, onnxruntime-node, zod
├── tsconfig.json
├── docs/superpowers/
│   ├── specs/                  # this design spec
│   └── plans/                  # implementation plan
├── models/                     # copied from handoff-member-c.zip
│   ├── rf.onnx
│   ├── xgb.onnx
│   └── mlp.onnx
├── config/                     # copied from handoff-member-c.zip
│   ├── feature_spec.json
│   └── model_manifest.json
├── src/
│   ├── index.ts                # server bootstrap (Bun.serve) & graceful shutdown
│   ├── app.ts                  # Hono app factory (dependency-injected for testing)
│   ├── config.ts               # typed runtime config (port, model, mode, thresholds, limits)
│   ├── ml/
│   │   ├── features.ts         # exact copy of handoff-member-c.zip features.ts
│   │   └── classifier.ts       # ONNX session manager & classifyRequest()
│   ├── db/
│   │   └── threat-log.ts       # bun:sqlite schema, insert, query, percentile metrics
│   ├── middleware/
│   │   └── ml-guard.ts         # Hono inline inspection middleware
│   └── routes/
│       ├── demo.ts             # /api/* demo REST endpoints
│       └── admin.ts            # /health, /admin/threats, /admin/metrics
├── scripts/
│   └── replay.ts               # live HTTP test runner (builtin & rest_api_eval.jsonl)
├── tests/
│   ├── classifier.test.ts
│   ├── ml-guard.test.ts
│   ├── threat-log.test.ts
│   └── app.test.ts
└── data/                       # runtime SQLite DB (gitignored)
```

**Runtime & Packages:** Bun `1.4.4+`, `hono`, `onnxruntime-node`, `zod` (for demo request payload validation), `bun:test` for tests.

---

## 3. ML Classifier Service (`src/ml/classifier.ts`)

### Model Loading & Selection
- Loads `config/feature_spec.json` and `config/model_manifest.json` once at startup.
- Creates `onnxruntime-node` `InferenceSession` instances (`executionProviders: ["cpu"]`) for the configured models (`rf`, `xgb`, `mlp`; preloads all three by default so live comparison via `X-ML-Model` adds zero cold-start latency, staying under ~120 MB total RSS).
- Default active model: `xgb` (highest offline F1 `0.9865` and `100%` REST SQLi/XSS recall, threshold `0.385068` from `model_manifest.json`). Configurable via `ML_MODEL` env var (`rf` = `0.47206`, `xgb` = `0.385068`, `mlp` = `0.755593`) and `ML_THRESHOLD` numeric override.

### Inference Contract
`classifyRequest(input: HttpRequestInput, options?: { model?: ModelName; threshold?: number }): Promise<ClassificationResult>`
1. Measures `t0 = performance.now()`.
2. Calls `extractFeatures(input, spec)` from `src/ml/features.ts` -> `Float32Array(1008)`.
3. Measures `t1 = performance.now()` (`extractMs = t1 - t0`).
4. Runs `session.run({ features: new ort.Tensor("float32", vec, [1, 1008]) })`.
5. Reads `score = Number(outputs.probabilities.data[1])`.
6. Measures `t2 = performance.now()` (`inferMs = t2 - t1`, `totalMs = t2 - t0`).
7. Returns `{ model, score, threshold, decision: score >= threshold ? "ATTACK" : "BENIGN", extractMs, inferMs, totalMs }`.

### Lifecycle
Exposes `close()` calling `session.release()` on all loaded sessions during server shutdown.

---

## 4. Inline Hono Middleware (`src/middleware/ml-guard.ts`)

### Route Scope
Mounted exclusively on `/api/*`. `/health` and `/admin/*` are mounted outside `mlGuard` so administrative inspection is never blocked by model false positives.

### Request Extraction & Stream Safety
For each request entering `/api/*`:
1. **Method & Path:** `method = c.req.method`, `path = c.req.path`.
2. **Raw Query String:** Extracted directly from `c.req.url` after `?` (without decoding) so `features.ts` executes its exact 2-pass `safeUrlDecode` without prior double-decoding.
3. **Body Cloning & Size Guard:**
   - Only read body for `POST`, `PUT`, `PATCH`, `DELETE`.
   - If `Content-Length` header exceeds `maxBodyBytes` (default `1_048_576` = 1 MiB), immediately return HTTP `413` (`{ error: "payload_too_large", maxBodyBytes }`).
   - Clone raw request via `await c.req.raw.clone().text()` so downstream handlers can still call `c.req.json()` or `c.req.text()` without stream-already-used errors.
   - Re-check `Buffer.byteLength(body, "utf8") > maxBodyBytes` after reading (guards chunked transfers without `Content-Length`) and return `413` if exceeded.
4. **Mode & Model Resolution:**
   - Default `mode` (`"block" | "monitor"`) and `model` (`"rf" | "xgb" | "mlp"`) come from runtime config.
   - When `allowHeaderOverrides` is `true` (default `true` for MVP local evaluation, explicitly disableable via `ML_ALLOW_HEADER_OVERRIDES=false`), `X-ML-Mode` (`block` | `monitor`) and `X-ML-Model` (`rf` | `xgb` | `mlp`) override per-request evaluation. Invalid header values return HTTP `400` (`{ error: "invalid_ml_override_header" }`) rather than silently falling back.

### Decision & Response Headers
- Every inspected response carries:
  - `X-ML-Model`: active model name (`rf` | `xgb` | `mlp`)
  - `X-ML-Score`: probability formatted to 6 decimals
  - `X-ML-Threshold`: active threshold formatted to 6 decimals
  - `X-ML-Decision`: `"BLOCKED"` | `"WOULD_BLOCK"` | `"ALLOWED"`
  - `X-ML-Latency-Ms`: `totalMs.toFixed(4)`
- When `decision === "ATTACK"` and `mode === "block"`:
  - `actionTaken = "BLOCKED"`, `statusCode = 403`
  - Logs record to SQLite and immediately returns `403 Forbidden`:
    ```json
    {
      "error": "blocked_by_ml_guard",
      "requestId": "<uuid>",
      "model": "xgb",
      "score": 0.994123,
      "threshold": 0.385068
    }
    ```
- When `decision === "ATTACK"` and `mode === "monitor"`:
  - `actionTaken = "WOULD_BLOCK"`
  - Calls `await next()`, logs final response status code to SQLite, and attaches `X-ML-*` headers.
- When `decision === "BENIGN"`:
  - `actionTaken = "ALLOWED"`
  - Calls `await next()`, logs final response status code to SQLite, and attaches `X-ML-*` headers.

---

## 5. Threat Logging & Observability (`src/db/threat-log.ts` & `src/routes/admin.ts`)

### SQLite Schema (`data/threats.db`)
Initialized with `PRAGMA journal_mode = WAL;` and `PRAGMA synchronous = NORMAL;`.

```sql
CREATE TABLE IF NOT EXISTS threat_logs (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  method TEXT NOT NULL,
  path TEXT NOT NULL,
  query_string TEXT NOT NULL,
  body_preview TEXT NOT NULL,
  model TEXT NOT NULL,
  score REAL NOT NULL,
  threshold REAL NOT NULL,
  mode TEXT NOT NULL,
  decision TEXT NOT NULL,
  action_taken TEXT NOT NULL,
  extract_ms REAL NOT NULL,
  infer_ms REAL NOT NULL,
  total_ms REAL NOT NULL,
  status_code INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_threat_logs_created_at ON threat_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_threat_logs_action ON threat_logs(action_taken);
```

- `body_preview` truncates bodies to 512 characters and `query_string` to 512 characters to cap storage growth during stress runs.

### Admin & Health Endpoints
- `GET /health` -> `200`: `{ status: "ok", defaultModel, loadedModels, mode, allowHeaderOverrides }`
- `GET /admin/threats?limit=50&action=BLOCKED&model=xgb` -> `200`: `{ count, items }` ordered by `created_at DESC` (`limit` clamped to `1..500`, default `50`).
- `GET /admin/metrics?model=xgb` -> `200`: `{ total, blocked, wouldBlock, allowed, blockRate, latencyMs: { mean, p50, p95, p99 } }` computed over stored `total_ms` values (optionally filtered by `model`).
- `DELETE /admin/threats` -> `200`: `{ deleted }` clears all rows so clean replay runs can be measured independently.

---

## 6. Demo REST API Routes (`src/routes/demo.ts`)

Four typed in-memory endpoints plus a catch-all `/api/v1/*` pass-through handler mounted under `/api/*` so both manual `curl` tests and `rest_api_eval.jsonl` replay traffic work without external databases or Anggota A's testbed:

1. `GET /api/users/search?q=...` -> returns `200` `{ query, results }` (filters static fixture users in memory; never touches SQL).
2. `POST /api/auth/login` -> validates `{ username: string, password: string }` via Zod (`400` on malformed JSON/schema), returns `200` `{ ok: true, username }`.
3. `POST /api/orders` -> validates nested JSON `{ orderId: string, items: Array<{ sku: string, qty: number }>, shippingNote?: string }`, returns `201` `{ ok: true, orderId, itemCount }`.
4. `POST /api/comments` -> validates `{ author: string, comment: string }`, returns `201` `{ ok: true, author, length }`.
5. `ALL /api/v1/*` -> echoes `200` `{ ok: true, method, path, query, bodyParsed }` (parsing JSON safely if `Content-Type` is JSON or body starts with `{`/`[`), enabling unmodified replay of `rest_api_eval.jsonl` paths (`/api/v1/comments`, `/api/v1/orders`, `/api/v1/products`, `/api/v1/audit/summary`).

---

## 7. Live Replay Harness (`scripts/replay.ts`)

CLI script (`bun run replay`) targeting a running server (`--url http://localhost:3000`, `--model xgb|rf|mlp`, `--mode block|monitor`, `--suite builtin|rest-eval`, `--reset`):
- `--reset` calls `DELETE /admin/threats` before starting.
- **`builtin` suite (~20 cases):** Benign REST JSON payloads (nested orders, user search, normal punctuation/comments) plus representative SQLi (`' OR 1=1--`, `UNION SELECT`, `SLEEP(5)`, double-encoded `%2527%2520OR%25201%253D1`) and XSS (`<script>alert(1)</script>`, `<svg onload=alert(1)>`, JSON-escaped `\u003cscript\u003e`) requests. Prints each request's HTTP status, `X-ML-Decision`, `X-ML-Score`, and `X-ML-Latency-Ms`.
- **`rest-eval` suite:** Reads `../capstone-ml/data/rest_eval/rest_api_eval.jsonl` (500 labeled requests), replays each row directly against its recorded `method`, `path` (`/api/v1/...`), `query_string`, and `body`, compares HTTP verdict (`403` or `X-ML-Decision: WOULD_BLOCK`) against ground-truth `label`, and prints live `TP`, `FP`, `TN`, `FN`, `Accuracy`, `Precision`, `Recall`, `F1`, `FPR`, plus client-observed HTTP round-trip `p50/p95/p99` ms and server `/admin/metrics`.

---

## 8. Error Handling & Testing Strategy

- **Fail-fast startup:** Missing ONNX files, missing `feature_spec.json`, or invalid `ML_MODEL` exits immediately with a clear error message.
- **Test coverage (`bun test`):**
  1. `tests/classifier.test.ts`: Loads `rf`, `xgb`, `mlp`, verifies output probabilities match expected shape/bounds and calibrated thresholds from `model_manifest.json`.
  2. `tests/threat-log.test.ts`: In-memory SQLite `:memory:` tests for insert, `body_preview` truncation, `action`/`model` filtering, and `p50/p95/p99` percentile math.
  3. `tests/ml-guard.test.ts`: Verifies `block` mode returns `403` on SQLi/XSS, `monitor` mode forwards with `X-ML-Decision: WOULD_BLOCK`, `c.req.json()` stays intact downstream via `raw.clone()`, `413` on oversized body, and invalid override header returns `400`.
  4. `tests/app.test.ts`: End-to-end `app.request(...)` tests across `/health`, `/api/*`, `/admin/threats`, and `/admin/metrics`.
