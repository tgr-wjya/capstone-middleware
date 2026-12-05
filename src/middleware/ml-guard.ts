import { randomUUID } from "node:crypto";
import type { MiddlewareHandler } from "hono";
import type { GuardMode, ModelName } from "../config.ts";
import type { ActionTaken, ThreatLogStore } from "../db/threat-log.ts";
import type { OnnxClassifier } from "../ml/classifier.ts";

export interface MlGuardOptions {
  classifier: OnnxClassifier;
  threatLog: ThreatLogStore;
  mode: GuardMode;
  maxBodyBytes: number;
  allowHeaderOverrides: boolean;
}

const BODY_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const VALID_MODES = new Set<GuardMode>(["block", "monitor"]);
const VALID_MODELS = new Set<ModelName>(["rf", "xgb", "mlp"]);

function extractRawQuery(url: string): string {
  const qIdx = url.indexOf("?");
  if (qIdx === -1) return "";
  const afterQ = url.slice(qIdx + 1);
  const hashIdx = afterQ.indexOf("#");
  return hashIdx === -1 ? afterQ : afterQ.slice(0, hashIdx);
}

async function readBodyBounded(
  rawReq: Request,
  maxBodyBytes: number,
): Promise<{ tooLarge: true } | { tooLarge: false; body: string }> {
  const cloned = rawReq.clone();
  if (!cloned.body) {
    return { tooLarge: false, body: "" };
  }

  const reader = cloned.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;
  let tooLarge = false;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;

      totalBytes += value.byteLength;
      if (totalBytes > maxBodyBytes) {
        tooLarge = true;
        break;
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  if (tooLarge) {
    await Promise.allSettled([cloned.body.cancel(), rawReq.body?.cancel()]);
    return { tooLarge: true };
  }

  if (totalBytes === 0) {
    return { tooLarge: false, body: "" };
  }

  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { tooLarge: false, body: new TextDecoder().decode(combined) };
}

export function mlGuard(options: MlGuardOptions): MiddlewareHandler {
  const loadedSet = new Set<ModelName>(options.classifier.loadedModels());

  return async (c, next) => {
    let activeMode: GuardMode = options.mode;
    let activeModel: ModelName = options.classifier.defaultModel();

    if (options.allowHeaderOverrides) {
      const modeHeader = c.req.header("X-ML-Mode");
      if (modeHeader !== undefined) {
        const normalized = modeHeader.trim().toLowerCase() as GuardMode;
        if (!VALID_MODES.has(normalized)) {
          return c.json(
            { error: "invalid_ml_override_header", header: "X-ML-Mode", value: modeHeader },
            400,
          );
        }
        activeMode = normalized;
      }

      const modelHeader = c.req.header("X-ML-Model");
      if (modelHeader !== undefined) {
        const normalized = modelHeader.trim().toLowerCase() as ModelName;
        if (!VALID_MODELS.has(normalized) || !loadedSet.has(normalized)) {
          return c.json(
            { error: "invalid_ml_override_header", header: "X-ML-Model", value: modelHeader },
            400,
          );
        }
        activeModel = normalized;
      }
    }

    const method = c.req.method.toUpperCase();
    const path = c.req.path;
    const query_string = extractRawQuery(c.req.url);

    let body = "";
    if (BODY_METHODS.has(method)) {
      const contentLengthHeader = c.req.header("Content-Length");
      if (contentLengthHeader !== undefined) {
        const declaredLength = Number(contentLengthHeader);
        if (Number.isFinite(declaredLength) && declaredLength > options.maxBodyBytes) {
          return c.json(
            { error: "payload_too_large", maxBodyBytes: options.maxBodyBytes },
            413,
          );
        }
      }

      const bodyResult = await readBodyBounded(c.req.raw, options.maxBodyBytes);
      if (bodyResult.tooLarge) {
        return c.json(
          { error: "payload_too_large", maxBodyBytes: options.maxBodyBytes },
          413,
        );
      }
      body = bodyResult.body;
    }

    const result = await options.classifier.classifyRequest(
      { method, path, query_string, body },
      { model: activeModel },
    );

    const requestId = randomUUID();
    const actionTaken: ActionTaken =
      result.decision === "ATTACK"
        ? activeMode === "block"
          ? "BLOCKED"
          : "WOULD_BLOCK"
        : "ALLOWED";

    if (actionTaken === "BLOCKED") {
      options.threatLog.insert({
        id: requestId,
        method,
        path,
        queryString: query_string,
        bodyPreview: body,
        model: result.model,
        score: result.score,
        threshold: result.threshold,
        mode: activeMode,
        decision: result.decision,
        actionTaken,
        extractMs: result.extractMs,
        inferMs: result.inferMs,
        totalMs: result.totalMs,
        statusCode: 403,
      });

      c.header("X-ML-Model", result.model);
      c.header("X-ML-Score", result.score.toFixed(6));
      c.header("X-ML-Threshold", result.threshold.toFixed(6));
      c.header("X-ML-Decision", actionTaken);
      c.header("X-ML-Latency-Ms", result.totalMs.toFixed(4));

      return c.json(
        {
          error: "blocked_by_ml_guard",
          requestId,
          model: result.model,
          score: result.score,
          threshold: result.threshold,
        },
        403,
      );
    }

    await next();

    c.header("X-ML-Model", result.model);
    c.header("X-ML-Score", result.score.toFixed(6));
    c.header("X-ML-Threshold", result.threshold.toFixed(6));
    c.header("X-ML-Decision", actionTaken);
    c.header("X-ML-Latency-Ms", result.totalMs.toFixed(4));

    options.threatLog.insert({
      id: requestId,
      method,
      path,
      queryString: query_string,
      bodyPreview: body,
      model: result.model,
      score: result.score,
      threshold: result.threshold,
      mode: activeMode,
      decision: result.decision,
      actionTaken,
      extractMs: result.extractMs,
      inferMs: result.inferMs,
      totalMs: result.totalMs,
      statusCode: c.res.status,
    });
  };
}
