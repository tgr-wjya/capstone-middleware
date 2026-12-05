export const ALL_MODEL_NAMES = [
  "rf",
  "xgb",
  "mlp",
  "rf_adapted",
  "xgb_adapted",
  "mlp_adapted",
] as const;

export type ModelName = (typeof ALL_MODEL_NAMES)[number];
export type GuardMode = "block" | "monitor";

export interface AppConfig {
  port: number;
  defaultModel: ModelName;
  mode: GuardMode;
  thresholdOverride: number | null;
  maxBodyBytes: number;
  allowHeaderOverrides: boolean;
  dbPath: string;
  modelsDir: string;
  featureSpecPath: string;
  manifestPath: string;
  adaptedModelsDir: string;
  adaptedFeatureSpecPath: string;
  adaptedManifestPath: string;
}

const VALID_MODELS = new Set<string>(ALL_MODEL_NAMES);
const VALID_MODES = new Set<GuardMode>(["block", "monitor"]);

export function isModelName(value: string): value is ModelName {
  return VALID_MODELS.has(value);
}

function parsePositiveInt(raw: string | undefined, fallback: number, name: string): number {
  if (raw === undefined || raw.trim() === "") return fallback;
  const parsed = Number(raw);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new Error(`Invalid ${name}: expected positive integer, got "${raw}"`);
  }
  return parsed;
}

function parseThreshold(raw: string | undefined): number | null {
  if (raw === undefined || raw.trim() === "") return null;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < 0 || parsed > 1) {
    throw new Error(`Invalid ML_THRESHOLD: expected number in [0, 1], got "${raw}"`);
  }
  return parsed;
}

function parseBool(raw: string | undefined, fallback: boolean, name: string): boolean {
  if (raw === undefined || raw.trim() === "") return fallback;
  const lowered = raw.trim().toLowerCase();
  if (lowered === "true") return true;
  if (lowered === "false") return false;
  throw new Error(`Invalid ${name}: expected "true" or "false", got "${raw}"`);
}

export function loadConfig(env: Record<string, string | undefined> = process.env): AppConfig {
  const rawModel = (env.ML_MODEL ?? "xgb").trim().toLowerCase();
  if (!isModelName(rawModel)) {
    throw new Error(
      `Invalid ML_MODEL: expected one of ${ALL_MODEL_NAMES.join(", ")}, got "${env.ML_MODEL}"`,
    );
  }

  const rawMode = (env.ML_MODE ?? "block").trim().toLowerCase() as GuardMode;
  if (!VALID_MODES.has(rawMode)) {
    throw new Error(`Invalid ML_MODE: expected block or monitor, got "${env.ML_MODE}"`);
  }

  return {
    port: parsePositiveInt(env.PORT, 3000, "PORT"),
    defaultModel: rawModel,
    mode: rawMode,
    thresholdOverride: parseThreshold(env.ML_THRESHOLD),
    maxBodyBytes: parsePositiveInt(env.ML_MAX_BODY_BYTES, 1_048_576, "ML_MAX_BODY_BYTES"),
    allowHeaderOverrides: parseBool(env.ML_ALLOW_HEADER_OVERRIDES, true, "ML_ALLOW_HEADER_OVERRIDES"),
    dbPath: env.DB_PATH?.trim() || "data/threats.db",
    modelsDir: env.MODELS_DIR?.trim() || "models",
    featureSpecPath: env.FEATURE_SPEC_PATH?.trim() || "config/feature_spec.json",
    manifestPath: env.MANIFEST_PATH?.trim() || "config/model_manifest.json",
    adaptedModelsDir: env.ADAPTED_MODELS_DIR?.trim() || "models",
    adaptedFeatureSpecPath: env.ADAPTED_FEATURE_SPEC_PATH?.trim() || "config/adapted/feature_spec.json",
    adaptedManifestPath: env.ADAPTED_MANIFEST_PATH?.trim() || "config/adapted/model_manifest.json",
  };
}
