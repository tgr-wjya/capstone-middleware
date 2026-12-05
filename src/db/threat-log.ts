import { Database } from "bun:sqlite";
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { GuardMode, ModelName } from "../config.ts";

export type ThreatDecision = "ATTACK" | "BENIGN";
export type ActionTaken = "BLOCKED" | "WOULD_BLOCK" | "ALLOWED";

export interface NewThreatLogInput {
  id: string;
  createdAt?: string;
  method: string;
  path: string;
  queryString: string;
  bodyPreview: string;
  model: ModelName;
  score: number;
  threshold: number;
  mode: GuardMode;
  decision: ThreatDecision;
  actionTaken: ActionTaken;
  extractMs: number;
  inferMs: number;
  totalMs: number;
  statusCode: number;
}

export interface ThreatLogRecord {
  id: string;
  created_at: string;
  method: string;
  path: string;
  query_string: string;
  body_preview: string;
  model: ModelName;
  score: number;
  threshold: number;
  mode: GuardMode;
  decision: ThreatDecision;
  action_taken: ActionTaken;
  extract_ms: number;
  infer_ms: number;
  total_ms: number;
  status_code: number;
}

export interface ThreatMetrics {
  total: number;
  blocked: number;
  wouldBlock: number;
  allowed: number;
  blockRate: number;
  latencyMs: {
    mean: number;
    p50: number;
    p95: number;
    p99: number;
  };
}

export interface ThreatLogStore {
  insert(entry: NewThreatLogInput): void;
  list(options?: { limit?: number; action?: ActionTaken; model?: ModelName }): ThreatLogRecord[];
  metrics(model?: ModelName): ThreatMetrics;
  clear(): number;
  close(): void;
}

const MAX_PREVIEW_LEN = 512;

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

export function createThreatLogStore(dbPath: string): ThreatLogStore {
  if (dbPath !== ":memory:") {
    mkdirSync(dirname(dbPath), { recursive: true });
  }

  const db = new Database(dbPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;

    CREATE TABLE IF NOT EXISTS threat_logs (
      id TEXT PRIMARY KEY,
      created_at TEXT NOT NULL,
      method TEXT NOT NULL,
      path TEXT NOT NULL,
      query_string TEXT NOT NULL,
      body_preview TEXT NOT NULL,
      model TEXT NOT NULL,
      score REAL NOT NULL,
      threshold REAL NOT NULL,
      mode TEXT NOT NULL,
      decision TEXT NOT NULL,
      action_taken TEXT NOT NULL,
      extract_ms REAL NOT NULL,
      infer_ms REAL NOT NULL,
      total_ms REAL NOT NULL,
      status_code INTEGER NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_threat_logs_created_at ON threat_logs(created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_threat_logs_action ON threat_logs(action_taken);
  `);

  const insertStmt = db.prepare(`
    INSERT INTO threat_logs (
      id, created_at, method, path, query_string, body_preview,
      model, score, threshold, mode, decision, action_taken,
      extract_ms, infer_ms, total_ms, status_code
    ) VALUES (
      $id, $created_at, $method, $path, $query_string, $body_preview,
      $model, $score, $threshold, $mode, $decision, $action_taken,
      $extract_ms, $infer_ms, $total_ms, $status_code
    )
  `);

  return {
    insert(entry: NewThreatLogInput): void {
      insertStmt.run({
        $id: entry.id,
        $created_at: entry.createdAt ?? new Date().toISOString(),
        $method: entry.method,
        $path: entry.path,
        $query_string: entry.queryString.slice(0, MAX_PREVIEW_LEN),
        $body_preview: entry.bodyPreview.slice(0, MAX_PREVIEW_LEN),
        $model: entry.model,
        $score: entry.score,
        $threshold: entry.threshold,
        $mode: entry.mode,
        $decision: entry.decision,
        $action_taken: entry.actionTaken,
        $extract_ms: entry.extractMs,
        $infer_ms: entry.inferMs,
        $total_ms: entry.totalMs,
        $status_code: entry.statusCode,
      });
    },

    list(options?: { limit?: number; action?: ActionTaken; model?: ModelName }): ThreatLogRecord[] {
      const limit = Math.min(500, Math.max(1, Math.trunc(options?.limit ?? 50)));
      const conditions: string[] = [];
      const params: Record<string, string | number> = { $limit: limit };

      if (options?.action) {
        conditions.push("action_taken = $action");
        params.$action = options.action;
      }
      if (options?.model) {
        conditions.push("model = $model");
        params.$model = options.model;
      }

      const where = conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";
      const sql = `SELECT * FROM threat_logs ${where} ORDER BY created_at DESC, rowid DESC LIMIT $limit`;
      return db.query(sql).all(params) as ThreatLogRecord[];
    },

    metrics(model?: ModelName): ThreatMetrics {
      const where = model ? "WHERE model = $model" : "";
      const params: Record<string, string> = model ? { $model: model } : {};

      const counts = db
        .query(
          `SELECT
            COUNT(*) AS total,
            COALESCE(SUM(CASE WHEN action_taken = 'BLOCKED' THEN 1 ELSE 0 END), 0) AS blocked,
            COALESCE(SUM(CASE WHEN action_taken = 'WOULD_BLOCK' THEN 1 ELSE 0 END), 0) AS would_block,
            COALESCE(SUM(CASE WHEN action_taken = 'ALLOWED' THEN 1 ELSE 0 END), 0) AS allowed
          FROM threat_logs ${where}`,
        )
        .get(params) as { total: number; blocked: number; would_block: number; allowed: number };

      const rows = db
        .query(`SELECT total_ms FROM threat_logs ${where} ORDER BY total_ms ASC`)
        .all(params) as Array<{ total_ms: number }>;

      const latencies = rows.map((r) => r.total_ms);
      const mean =
        latencies.length > 0
          ? latencies.reduce((acc, v) => acc + v, 0) / latencies.length
          : 0;

      return {
        total: counts.total,
        blocked: counts.blocked,
        wouldBlock: counts.would_block,
        allowed: counts.allowed,
        blockRate: counts.total > 0 ? counts.blocked / counts.total : 0,
        latencyMs: {
          mean,
          p50: percentile(latencies, 50),
          p95: percentile(latencies, 95),
          p99: percentile(latencies, 99),
        },
      };
    },

    clear(): number {
      const result = db.run("DELETE FROM threat_logs");
      return result.changes;
    },

    close(): void {
      db.close();
    },
  };
}
