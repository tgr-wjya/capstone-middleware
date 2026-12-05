import { Hono } from "hono";
import type { AppConfig } from "./config.ts";
import type { ThreatLogStore } from "./db/threat-log.ts";
import { mlGuard } from "./middleware/ml-guard.ts";
import type { OnnxClassifier } from "./ml/classifier.ts";
import { createAdminRoutes } from "./routes/admin.ts";
import { createDemoRoutes } from "./routes/demo.ts";

export interface AppDeps {
  config: AppConfig;
  classifier: OnnxClassifier;
  threatLog: ThreatLogStore;
}

export function createApp(deps: AppDeps): Hono {
  const app = new Hono();

  app.route("/", createAdminRoutes(deps));

  app.use(
    "/api/*",
    mlGuard({
      classifier: deps.classifier,
      threatLog: deps.threatLog,
      mode: deps.config.mode,
      maxBodyBytes: deps.config.maxBodyBytes,
      allowHeaderOverrides: deps.config.allowHeaderOverrides,
    }),
  );

  app.route("/api", createDemoRoutes());

  return app;
}
