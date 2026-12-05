import { Hono } from "hono";
import type { AppConfig, ModelName } from "../config.ts";
import type { ActionTaken, ThreatLogStore } from "../db/threat-log.ts";
import type { OnnxClassifier } from "../ml/classifier.ts";

const VALID_ACTIONS = new Set<ActionTaken>(["BLOCKED", "WOULD_BLOCK", "ALLOWED"]);
const VALID_MODELS = new Set<ModelName>(["rf", "xgb", "mlp"]);

export function createAdminRoutes(deps: {
  config: AppConfig;
  classifier: OnnxClassifier;
  threatLog: ThreatLogStore;
}): Hono {
  const admin = new Hono();

  admin.get("/health", (c) => {
    return c.json({
      status: "ok",
      defaultModel: deps.classifier.defaultModel(),
      loadedModels: deps.classifier.loadedModels(),
      mode: deps.config.mode,
      allowHeaderOverrides: deps.config.allowHeaderOverrides,
    });
  });

  admin.get("/admin/threats", (c) => {
    const rawLimit = c.req.query("limit");
    let limit: number | undefined;
    if (rawLimit !== undefined) {
      const parsed = Number(rawLimit);
      if (!Number.isInteger(parsed) || parsed <= 0) {
        return c.json({ error: "invalid_query_param", param: "limit" }, 400);
      }
      limit = parsed;
    }

    const rawAction = c.req.query("action");
    let action: ActionTaken | undefined;
    if (rawAction !== undefined) {
      const normalized = rawAction.trim().toUpperCase() as ActionTaken;
      if (!VALID_ACTIONS.has(normalized)) {
        return c.json({ error: "invalid_query_param", param: "action" }, 400);
      }
      action = normalized;
    }

    const rawModel = c.req.query("model");
    let model: ModelName | undefined;
    if (rawModel !== undefined) {
      const normalized = rawModel.trim().toLowerCase() as ModelName;
      if (!VALID_MODELS.has(normalized)) {
        return c.json({ error: "invalid_query_param", param: "model" }, 400);
      }
      model = normalized;
    }

    const items = deps.threatLog.list({ limit, action, model });
    return c.json({ count: items.length, items });
  });

  admin.get("/admin/metrics", (c) => {
    const rawModel = c.req.query("model");
    let model: ModelName | undefined;
    if (rawModel !== undefined) {
      const normalized = rawModel.trim().toLowerCase() as ModelName;
      if (!VALID_MODELS.has(normalized)) {
        return c.json({ error: "invalid_query_param", param: "model" }, 400);
      }
      model = normalized;
    }

    return c.json(deps.threatLog.metrics(model));
  });

  admin.delete("/admin/threats", (c) => {
    const deleted = deps.threatLog.clear();
    return c.json({ deleted });
  });

  return admin;
}
