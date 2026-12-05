# capstone-middleware

Reference Bun + Hono HTTP middleware for inline SQLi and XSS detection using the exported ONNX models from `capstone-ml`.

## what it does

- Loads baseline (`rf.onnx`, `xgb.onnx`, `mlp.onnx`) and optional domain-adapted (`rf_adapted.onnx`, `xgb_adapted.onnx`, `mlp_adapted.onnx`) models with their respective `feature_spec.json` and calibrated thresholds on startup.
- Inspects `/api/*` query strings and cloned JSON/text request bodies via `src/middleware/ml-guard.ts` without breaking downstream `c.req.json()` handlers.
- Supports `block` mode (HTTP `403` JSON rejection) and `monitor` mode (`WOULD_BLOCK` header + pass-through) plus per-request `X-ML-Model` / `X-ML-Mode` overrides in local demo mode.
- Logs every request verdict and `extract_ms` / `infer_ms` / `total_ms` latency to `bun:sqlite` (`data/threats.db`), exposed at `/admin/threats` and `/admin/metrics`.
- Provides built-in `/api/*` demo routes and `/api/v1/*` replay routes so the middleware can be verified standalone.

## setup

```bash
bun install
```

Environment variables (all optional):

- `PORT` (default `3000`)
- `ML_MODEL` (`rf` | `xgb` | `mlp` | `rf_adapted` | `xgb_adapted` | `mlp_adapted`, default `xgb`)
- `ML_MODE` (`block` | `monitor`, default `block`)
- `ML_THRESHOLD` (optional float in `0..1` overriding `model_manifest.json`)
- `ML_MAX_BODY_BYTES` (default `1048576`)
- `ML_ALLOW_HEADER_OVERRIDES` (`true` | `false`, default `true`)
- `DB_PATH` (default `data/threats.db`)

## usage

Start the server:

```bash
bun run dev
```

Send live requests:

```bash
# Benign search (allowed)
curl -i "http://localhost:3000/api/users/search?q=alice"

# SQL injection attempt (blocked with HTTP 403)
curl -i "http://localhost:3000/api/users/search?q=%27%20OR%201%3D1--"

# Monitor mode on structured REST JSON
curl -i -X POST http://localhost:3000/api/orders \
  -H "Content-Type: application/json" \
  -H "X-ML-Mode: monitor" \
  -d '{"orderId":"ORD-1","items":[{"sku":"ITEM-38","qty":2}]}'

# Inspect logs and latency percentiles
curl http://localhost:3000/admin/metrics
curl "http://localhost:3000/admin/threats?limit=20"
```

Run the replay harness against a running server:

```bash
bun run replay --suite builtin --reset
bun run replay --suite builtin --model xgb_adapted --reset
bun run replay --suite rest-eval --model xgb --mode monitor --reset
bun run replay --suite rest-eval --model xgb_adapted --mode monitor --reset
```

## test

```bash
bun test
bun run typecheck
```

## stack

- Bun `1.4.4+`
- Hono
- `onnxruntime-node`
- `bun:sqlite`
- Zod
- TypeScript

## find me

- GitHub: https://github.com/tgr-wjya

---

made with ◉‿◉
