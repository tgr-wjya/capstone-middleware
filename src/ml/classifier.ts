import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import * as ort from "onnxruntime-node";
import type { ModelName } from "../config.ts";
import { extractFeatures, loadFeatureSpec, type HttpRequestInput } from "./features.ts";

export interface ClassificationResult {
  model: ModelName;
  score: number;
  threshold: number;
  decision: "ATTACK" | "BENIGN";
  extractMs: number;
  inferMs: number;
  totalMs: number;
}

export interface OnnxClassifier {
  defaultModel(): ModelName;
  loadedModels(): ModelName[];
  thresholdFor(model: ModelName): number;
  classifyRequest(
    input: HttpRequestInput,
    options?: { model?: ModelName; threshold?: number },
  ): Promise<ClassificationResult>;
  close(): Promise<void>;
}

export interface CreateOnnxClassifierOptions {
  defaultModel: ModelName;
  thresholdOverride: number | null;
  modelsDir: string;
  featureSpecPath: string;
  manifestPath: string;
  preloadModels?: ModelName[];
}

interface ManifestShape {
  n_features: number;
  models: Record<string, { calibrated_threshold_fpr_1pct: number }>;
}

const ALL_MODELS: ModelName[] = ["rf", "xgb", "mlp"];

export async function createOnnxClassifier(
  options: CreateOnnxClassifierOptions,
): Promise<OnnxClassifier> {
  const spec = loadFeatureSpec(resolve(options.featureSpecPath));
  const manifest = JSON.parse(readFileSync(resolve(options.manifestPath), "utf-8")) as ManifestShape;

  const modelsToLoad = Array.from(
    new Set<ModelName>(options.preloadModels ?? ALL_MODELS),
  );
  if (!modelsToLoad.includes(options.defaultModel)) {
    modelsToLoad.push(options.defaultModel);
  }

  const sessions = new Map<ModelName, ort.InferenceSession>();
  const thresholds = new Map<ModelName, number>();

  for (const name of modelsToLoad) {
    const manifestEntry = manifest.models[name];
    if (!manifestEntry || !Number.isFinite(manifestEntry.calibrated_threshold_fpr_1pct)) {
      throw new Error(`Missing calibrated threshold in manifest for model "${name}"`);
    }
    const threshold = options.thresholdOverride ?? Number(manifestEntry.calibrated_threshold_fpr_1pct);
    thresholds.set(name, threshold);

    const onnxPath = resolve(options.modelsDir, `${name}.onnx`);
    const session = await ort.InferenceSession.create(onnxPath, {
      executionProviders: ["cpu"],
    });
    sessions.set(name, session);
  }

  return {
    defaultModel(): ModelName {
      return options.defaultModel;
    },

    loadedModels(): ModelName[] {
      return Array.from(sessions.keys());
    },

    thresholdFor(model: ModelName): number {
      const value = thresholds.get(model);
      if (value === undefined) {
        throw new Error(`Model "${model}" is not loaded`);
      }
      return value;
    },

    async classifyRequest(
      input: HttpRequestInput,
      callOpts?: { model?: ModelName; threshold?: number },
    ): Promise<ClassificationResult> {
      const model = callOpts?.model ?? options.defaultModel;
      const session = sessions.get(model);
      if (!session) {
        throw new Error(`Model "${model}" is not loaded`);
      }
      const threshold = callOpts?.threshold ?? thresholds.get(model)!;

      const t0 = performance.now();
      const vec = extractFeatures(input, spec);
      const t1 = performance.now();
      const tensor = new ort.Tensor("float32", vec, [1, spec.total_features]);
      const outputs = await session.run({ features: tensor });
      const t2 = performance.now();

      const probs = outputs.probabilities?.data;
      if (!probs || probs.length < 2) {
        throw new Error(`Unexpected ONNX output shape from model "${model}"`);
      }
      const score = Number(probs[1]);
      const extractMs = t1 - t0;
      const inferMs = t2 - t1;

      return {
        model,
        score,
        threshold,
        decision: score >= threshold ? "ATTACK" : "BENIGN",
        extractMs,
        inferMs,
        totalMs: extractMs + inferMs,
      };
    },

    async close(): Promise<void> {
      for (const session of sessions.values()) {
        const releasable = session as unknown as { release?: () => Promise<void> };
        if (typeof releasable.release === "function") {
          await releasable.release();
        }
      }
      sessions.clear();
    },
  };
}
