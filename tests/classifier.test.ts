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
      adaptedModelsDir: "models",
      adaptedFeatureSpecPath: "config/adapted/feature_spec.json",
      adaptedManifestPath: "config/adapted/model_manifest.json",
    });
  });

  afterAll(async () => {
    await classifier.close();
  });

  test("loads baseline and adapted models with manifest calibrated thresholds", () => {
    expect(classifier.defaultModel()).toBe("xgb");
    expect(classifier.loadedModels().sort()).toEqual([
      "mlp",
      "mlp_adapted",
      "rf",
      "rf_adapted",
      "xgb",
      "xgb_adapted",
    ]);
    expect(classifier.thresholdFor("rf")).toBeCloseTo(0.47206, 5);
    expect(classifier.thresholdFor("xgb")).toBeCloseTo(0.385068, 6);
    expect(classifier.thresholdFor("mlp")).toBeCloseTo(0.755593, 6);
    expect(classifier.thresholdFor("xgb_adapted")).toBeGreaterThan(0);
  });

  test("adapted xgb_adapted catches script XSS and allows missing adapted files when baseline default is used", async () => {
    const xssScript = await classifier.classifyRequest(
      {
        method: "POST",
        path: "/api/comments",
        query_string: "",
        body: JSON.stringify({ author: "mallory", comment: "<script>alert(1)</script>" }),
      },
      { model: "xgb_adapted" },
    );
    expect(xssScript.model).toBe("xgb_adapted");
    expect(xssScript.decision).toBe("ATTACK");

    const baseOnly = await createOnnxClassifier({
      defaultModel: "xgb",
      thresholdOverride: null,
      modelsDir: "models",
      featureSpecPath: "config/feature_spec.json",
      manifestPath: "config/model_manifest.json",
      adaptedModelsDir: "models",
      adaptedFeatureSpecPath: "config/adapted/missing_spec.json",
      adaptedManifestPath: "config/adapted/missing_manifest.json",
    });
    expect(baseOnly.loadedModels().sort()).toEqual(["mlp", "rf", "xgb"]);
    await baseOnly.close();

    await expect(
      createOnnxClassifier({
        defaultModel: "xgb_adapted",
        thresholdOverride: null,
        modelsDir: "models",
        featureSpecPath: "config/feature_spec.json",
        manifestPath: "config/model_manifest.json",
        adaptedModelsDir: "models",
        adaptedFeatureSpecPath: "config/adapted/missing_spec.json",
        adaptedManifestPath: "config/adapted/missing_manifest.json",
      }),
    ).rejects.toThrow();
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
        body: JSON.stringify({
          user: { id: 268, search: "<details open ontoggle=alert(1)>" },
          meta: { source: "web-client", locale: "id-ID" },
        }),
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
