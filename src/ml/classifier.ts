import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import * as ort from "onnxruntime-node";
import type { ModelName } from "../config.ts";
import {
  extractFeatures,
  loadFeatureSpec,
  type FeatureSpec,
  type HttpRequestInput,
} from "./features.ts";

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
  adaptedModelsDir?: string;
  adaptedFeatureSpecPath?: string;
  adaptedManifestPath?: string;
  preloadModels?: ModelName[];
}

interface ManifestShape {
  n_features: number;
  models: Record<string, { calibrated_threshold_fpr_1pct: number }>;
}

interface LoadedProfile {
  session: ort.InferenceSession;
  spec: FeatureSpec;
  threshold: number;
}

const BASELINE_MODELS: ModelName[] = ["rf", "xgb", "mlp"];
const ADAPTED_MODELS: ModelName[] = ["rf_adapted", "xgb_adapted", "mlp_adapted"];

async function loadGroup(
  names: ModelName[],
  modelsDir: string,
  featureSpecPath: string,
  manifestPath: string,
  thresholdOverride: number | null,
  profiles: Map<ModelName, LoadedProfile>,
): Promise<void> {
  if (names.length === 0) return;

  const spec = loadFeatureSpec(resolve(featureSpecPath));
  const manifest = JSON.parse(readFileSync(resolve(manifestPath), "utf-8")) as ManifestShape;

  for (const name of names) {
    const manifestEntry = manifest.models[name];
    if (!manifestEntry || !Number.isFinite(manifestEntry.calibrated_threshold_fpr_1pct)) {
      throw new Error(`Missing calibrated threshold in manifest for model "${name}"`);
    }
    const threshold = thresholdOverride ?? Number(manifestEntry.calibrated_threshold_fpr_1pct);
    const onnxPath = resolve(modelsDir, `${name}.onnx`);
    const session = await ort.InferenceSession.create(onnxPath, {
      executionProviders: ["cpu"],
    });
    profiles.set(name, { session, spec, threshold });
  }
}

async function releaseProfiles(profiles: Map<ModelName, LoadedProfile>): Promise<void> {
  for (const profile of profiles.values()) {
    const releasable = profile.session as unknown as { release?: () => Promise<void> };
    if (typeof releasable.release === "function") {
      await releasable.release();
    }
  }
  profiles.clear();
}

export async function createOnnxClassifier(
  options: CreateOnnxClassifierOptions,
): Promise<OnnxClassifier> {
  const requested = options.preloadModels
    ? Array.from(new Set<ModelName>([...options.preloadModels, options.defaultModel]))
    : [...BASELINE_MODELS, ...ADAPTED_MODELS];

  const baselineTargets = requested.filter((m) => BASELINE_MODELS.includes(m));
  const adaptedTargets = requested.filter((m) => ADAPTED_MODELS.includes(m));

  const profiles = new Map<ModelName, LoadedProfile>();

  try {
    await loadGroup(
      baselineTargets,
      options.modelsDir,
      options.featureSpecPath,
      options.manifestPath,
      options.thresholdOverride,
      profiles,
    );

    if (
      adaptedTargets.length > 0 &&
      options.adaptedFeatureSpecPath &&
      options.adaptedManifestPath &&
      existsSync(resolve(options.adaptedFeatureSpecPath)) &&
      existsSync(resolve(options.adaptedManifestPath))
    ) {
      await loadGroup(
        adaptedTargets,
        options.adaptedModelsDir ?? options.modelsDir,
        options.adaptedFeatureSpecPath,
        options.adaptedManifestPath,
        options.thresholdOverride,
        profiles,
      );
    }

    if (!profiles.has(options.defaultModel)) {
      throw new Error(
        `Default model "${options.defaultModel}" could not be loaded (missing artifacts)`,
      );
    }
  } catch (err) {
    await releaseProfiles(profiles);
    throw err;
  }

  return {
    defaultModel(): ModelName {
      return options.defaultModel;
    },

    loadedModels(): ModelName[] {
      return Array.from(profiles.keys());
    },

    thresholdFor(model: ModelName): number {
      const profile = profiles.get(model);
      if (!profile) {
        throw new Error(`Model "${model}" is not loaded`);
      }
      return profile.threshold;
    },

    async classifyRequest(
      input: HttpRequestInput,
      callOpts?: { model?: ModelName; threshold?: number },
    ): Promise<ClassificationResult> {
      const model = callOpts?.model ?? options.defaultModel;
      const profile = profiles.get(model);
      if (!profile) {
        throw new Error(`Model "${model}" is not loaded`);
      }
      const threshold = callOpts?.threshold ?? profile.threshold;

      const t0 = performance.now();
      const vec = extractFeatures(input, profile.spec);
      const t1 = performance.now();
      const tensor = new ort.Tensor("float32", vec, [1, profile.spec.total_features]);
      const outputs = await profile.session.run({ features: tensor });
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
      await releaseProfiles(profiles);
    },
  };
}
