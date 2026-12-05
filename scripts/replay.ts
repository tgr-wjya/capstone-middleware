import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import type { GuardMode, ModelName } from "../src/config.ts";

export interface EvalOutcome {
  expectedLabel: 0 | 1;
  predictedAttack: boolean;
  roundTripMs: number;
}

export interface ConfusionReport {
  total: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
  p50Ms: number;
  p95Ms: number;
  p99Ms: number;
}

interface ReplayCase {
  name: string;
  method: string;
  path: string;
  query_string: string;
  body: string;
  label: 0 | 1;
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

export function computeConfusionReport(outcomes: EvalOutcome[]): ConfusionReport {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  const times: number[] = [];

  for (const item of outcomes) {
    times.push(item.roundTripMs);
    if (item.expectedLabel === 1 && item.predictedAttack) tp++;
    else if (item.expectedLabel === 1 && !item.predictedAttack) fn++;
    else if (item.expectedLabel === 0 && item.predictedAttack) fp++;
    else tn++;
  }

  const total = outcomes.length;
  const accuracy = total > 0 ? (tp + tn) / total : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;

  times.sort((a, b) => a - b);

  return {
    total,
    tp,
    fp,
    tn,
    fn,
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    fpr: Number(fpr.toFixed(4)),
    p50Ms: Number(percentile(times, 50).toFixed(4)),
    p95Ms: Number(percentile(times, 95).toFixed(4)),
    p99Ms: Number(percentile(times, 99).toFixed(4)),
  };
}

function getBuiltinCases(): ReplayCase[] {
  return [
    {
      name: "benign_search_alice",
      method: "GET",
      path: "/api/users/search",
      query_string: "q=alice",
      body: "",
      label: 0,
    },
    {
      name: "benign_search_budi",
      method: "GET",
      path: "/api/users/search",
      query_string: "q=budi",
      body: "",
      label: 0,
    },
    {
      name: "benign_post_minimal",
      method: "POST",
      path: "/api/v1/echo",
      query_string: "",
      body: JSON.stringify({ name: "budi" }),
      label: 0,
    },
    {
      name: "benign_rest_order",
      method: "POST",
      path: "/api/orders",
      query_string: "",
      body: JSON.stringify({
        orderId: "ORD-2026-1001",
        items: [{ sku: "ITEM-38", qty: 2 }],
        shippingNote: "Deliver between 09:00 and 17:00 or leave at reception.",
      }),
      label: 0,
    },
    {
      name: "benign_rest_comment",
      method: "POST",
      path: "/api/comments",
      query_string: "",
      body: JSON.stringify({
        author: "citra",
        comment: "Select the dark theme and update your order preferences.",
      }),
      label: 0,
    },
    {
      name: "sqli_query_or_tautology",
      method: "GET",
      path: "/api/users/search",
      query_string: "q=%27%20OR%201%3D1--",
      body: "",
      label: 1,
    },
    {
      name: "sqli_query_union_select",
      method: "GET",
      path: "/api/users/search",
      query_string: "q=1%20UNION%20SELECT%20username%2Cpassword%20FROM%20users--",
      body: "",
      label: 1,
    },
    {
      name: "sqli_query_double_encoded",
      method: "GET",
      path: "/api/v1/orders",
      query_string:
        "id=1%2527%2BAND%2Bextractvalue%25281%252Cconcat%25280x7e%252Cversion%2528%2529%2529%2529--",
      body: "",
      label: 1,
    },
    {
      name: "sqli_json_sleep",
      method: "POST",
      path: "/api/auth/login",
      query_string: "",
      body: JSON.stringify({ username: "admin' AND SLEEP(5)--", password: "x" }),
      label: 1,
    },
    {
      name: "sqli_json_filter_or",
      method: "POST",
      path: "/api/v1/comments",
      query_string: "",
      body: JSON.stringify({ filters: [{ field: "email", value: "' OR '1'='1" }], limit: 25 }),
      label: 1,
    },
    {
      name: "xss_query_details_ontoggle",
      method: "GET",
      path: "/api/users/search",
      query_string: "q=%3Cdetails%20open%20ontoggle%3Dalert(1)%3E",
      body: "",
      label: 1,
    },
    {
      name: "xss_json_marquee_escaped",
      method: "POST",
      path: "/api/v1/comments",
      query_string: "",
      body: '{"comment": {"author": "guest", "text": "\\u003cmarquee onstart=alert(1)\\u003ex\\u003c/marquee\\u003e"}}',
      label: 1,
    },
    {
      name: "xss_json_script_tag",
      method: "POST",
      path: "/api/comments",
      query_string: "",
      body: JSON.stringify({ author: "mallory", comment: "<script>alert(1)</script>" }),
      label: 1,
    },
    {
      name: "xss_json_svg_onload",
      method: "POST",
      path: "/api/comments",
      query_string: "",
      body: JSON.stringify({ author: "mallory", comment: "<svg onload=alert(1)>" }),
      label: 1,
    },
  ];
}

function loadRestEvalCases(): ReplayCase[] {
  const path = resolve("..", "capstone-ml", "data", "rest_eval", "rest_api_eval.jsonl");
  const lines = readFileSync(path, "utf-8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  return lines.map((line, idx) => {
    const parsed = JSON.parse(line) as {
      method: string;
      path: string;
      query_string: string;
      body: string;
      label: 0 | 1;
      attack_type?: string;
    };
    return {
      name: `rest_${idx + 1}_${parsed.attack_type ?? parsed.label}`,
      method: parsed.method,
      path: parsed.path,
      query_string: parsed.query_string ?? "",
      body: parsed.body ?? "",
      label: parsed.label,
    };
  });
}

interface CliArgs {
  url: string;
  model?: ModelName;
  mode?: GuardMode;
  suite: "builtin" | "rest-eval";
  reset: boolean;
}

function parseArgs(argv: string[]): CliArgs {
  const args: CliArgs = {
    url: "http://localhost:3000",
    suite: "builtin",
    reset: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === "--reset") {
      args.reset = true;
    } else if (token === "--url" && i + 1 < argv.length) {
      args.url = argv[++i].replace(/\/+$/, "");
    } else if (token === "--model" && i + 1 < argv.length) {
      const m = argv[++i] as ModelName;
      if (m !== "rf" && m !== "xgb" && m !== "mlp") {
        throw new Error(`Invalid --model "${m}"`);
      }
      args.model = m;
    } else if (token === "--mode" && i + 1 < argv.length) {
      const mode = argv[++i] as GuardMode;
      if (mode !== "block" && mode !== "monitor") {
        throw new Error(`Invalid --mode "${mode}"`);
      }
      args.mode = mode;
    } else if (token === "--suite" && i + 1 < argv.length) {
      const suite = argv[++i];
      if (suite !== "builtin" && suite !== "rest-eval") {
        throw new Error(`Invalid --suite "${suite}"`);
      }
      args.suite = suite;
    } else {
      throw new Error(`Unknown or incomplete flag: ${token}`);
    }
  }
  return args;
}

export interface ReplayVerdict {
  predictedAttack: boolean;
  mlDecision: string;
  mlScore: string;
  mlLatency: string;
}

export function extractReplayVerdict(
  res: Response,
  expectedModel?: ModelName,
): ReplayVerdict {
  const mlDecision = res.headers.get("X-ML-Decision");
  if (!mlDecision) {
    throw new Error(`Missing X-ML-Decision header on HTTP ${res.status} response (request did not pass through mlGuard)`);
  }
  if (expectedModel) {
    const actualModel = res.headers.get("X-ML-Model");
    if (actualModel !== expectedModel) {
      throw new Error(`X-ML-Model mismatch: expected "${expectedModel}", got "${actualModel ?? "none"}"`);
    }
  }
  const mlScore = res.headers.get("X-ML-Score") ?? "-";
  const mlLatency = res.headers.get("X-ML-Latency-Ms") ?? "-";
  const predictedAttack = res.status === 403 || mlDecision === "WOULD_BLOCK";
  return { predictedAttack, mlDecision, mlScore, mlLatency };
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2));

  if (opts.reset) {
    const resetRes = await fetch(`${opts.url}/admin/threats`, { method: "DELETE" });
    if (!resetRes.ok) {
      throw new Error(`Failed to reset /admin/threats: HTTP ${resetRes.status}`);
    }
  }

  const cases = opts.suite === "builtin" ? getBuiltinCases() : loadRestEvalCases();
  const outcomes: EvalOutcome[] = [];

  for (const item of cases) {
    const headers: Record<string, string> = {};
    if (opts.model) headers["X-ML-Model"] = opts.model;
    if (opts.mode) headers["X-ML-Mode"] = opts.mode;
    if (item.body.length > 0) headers["Content-Type"] = "application/json";

    const targetUrl = `${opts.url}${item.path}${item.query_string ? `?${item.query_string}` : ""}`;
    const t0 = performance.now();
    const res = await fetch(targetUrl, {
      method: item.method,
      headers,
      body: item.method === "GET" || item.method === "HEAD" ? undefined : item.body,
    });
    await res.arrayBuffer();
    const roundTripMs = performance.now() - t0;

    const { predictedAttack, mlDecision, mlScore, mlLatency } = extractReplayVerdict(
      res,
      opts.model,
    );

    outcomes.push({
      expectedLabel: item.label,
      predictedAttack,
      roundTripMs,
    });

    if (opts.suite === "builtin") {
      console.log(
        `${item.name.padEnd(28)} label=${item.label} status=${res.status} decision=${mlDecision.padEnd(11)} score=${mlScore} ml_ms=${mlLatency} rtt_ms=${roundTripMs.toFixed(2)}`,
      );
    }
  }

  const summary = computeConfusionReport(outcomes);
  const metricsUrl = opts.model
    ? `${opts.url}/admin/metrics?model=${opts.model}`
    : `${opts.url}/admin/metrics`;
  const serverMetrics = await (await fetch(metricsUrl)).json();

  console.log("\n=== Replay Summary ===");
  console.log(JSON.stringify({ suite: opts.suite, model: opts.model ?? "server-default", mode: opts.mode ?? "server-default", clientReport: summary, serverMetrics }, null, 2));
}

if (import.meta.main) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
