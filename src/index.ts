import { createApp } from "./app.ts";
import { loadConfig } from "./config.ts";
import { createThreatLogStore } from "./db/threat-log.ts";
import { createOnnxClassifier } from "./ml/classifier.ts";

async function main(): Promise<void> {
  const config = loadConfig();
  const classifier = await createOnnxClassifier({
    defaultModel: config.defaultModel,
    thresholdOverride: config.thresholdOverride,
    modelsDir: config.modelsDir,
    featureSpecPath: config.featureSpecPath,
    manifestPath: config.manifestPath,
    adaptedModelsDir: config.adaptedModelsDir,
    adaptedFeatureSpecPath: config.adaptedFeatureSpecPath,
    adaptedManifestPath: config.adaptedManifestPath,
  });
  const threatLog = createThreatLogStore(config.dbPath);
  const app = createApp({ config, classifier, threatLog });

  const server = Bun.serve({
    port: config.port,
    fetch: app.fetch,
  });

  console.log(
    JSON.stringify({
      event: "server_started",
      port: server.port,
      defaultModel: classifier.defaultModel(),
      loadedModels: classifier.loadedModels(),
      mode: config.mode,
      allowHeaderOverrides: config.allowHeaderOverrides,
      dbPath: config.dbPath,
    }),
  );

  const shutdown = async () => {
    server.stop(true);
    threatLog.close();
    await classifier.close();
    process.exit(0);
  };

  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
