import { describe, expect, test } from "bun:test";
import { isModelName, loadConfig } from "../src/config.ts";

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
    expect(cfg.adaptedModelsDir).toBe("models");
    expect(cfg.adaptedFeatureSpecPath).toBe("config/adapted/feature_spec.json");
    expect(cfg.adaptedManifestPath).toBe("config/adapted/model_manifest.json");
  });

  test("parses overrides and rejects invalid model or mode", () => {
    const cfg = loadConfig({
      PORT: "4100",
      ML_MODEL: "xgb_adapted",
      ML_MODE: "monitor",
      ML_THRESHOLD: "0.6",
      ML_MAX_BODY_BYTES: "2048",
      ML_ALLOW_HEADER_OVERRIDES: "false",
    });
    expect(cfg.port).toBe(4100);
    expect(cfg.defaultModel).toBe("xgb_adapted");
    expect(cfg.mode).toBe("monitor");
    expect(cfg.thresholdOverride).toBe(0.6);
    expect(cfg.maxBodyBytes).toBe(2048);
    expect(cfg.allowHeaderOverrides).toBe(false);
    expect(isModelName("rf_adapted")).toBe(true);
    expect(isModelName("svm")).toBe(false);

    expect(() => loadConfig({ ML_MODEL: "svm" })).toThrow();
    expect(() => loadConfig({ ML_MODE: "drop" })).toThrow();
    expect(() => loadConfig({ ML_THRESHOLD: "1.5" })).toThrow();
  });
});
