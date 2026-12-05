import { Hono, type Context } from "hono";
import { z } from "zod";

const FIXTURE_USERS = [
  { id: 1, username: "alice", role: "engineer" },
  { id: 2, username: "budi", role: "analyst" },
  { id: 3, username: "citra", role: "operator" },
  { id: 4, username: "dimas", role: "admin" },
  { id: 5, username: "eka", role: "reviewer" },
];

const LoginSchema = z.object({
  username: z.string().min(1),
  password: z.string().min(1),
});

const OrderSchema = z.object({
  orderId: z.string().min(1),
  items: z
    .array(
      z.object({
        sku: z.string().min(1),
        qty: z.number().int().positive(),
      }),
    )
    .min(1),
  shippingNote: z.string().optional(),
});

const CommentSchema = z.object({
  author: z.string().min(1),
  comment: z.string().min(1),
});

async function parseJsonWithSchema<T>(
  c: Context,
  schema: z.ZodType<T>,
): Promise<{ ok: true; data: T } | { ok: false; detail: string }> {
  let raw: unknown;
  try {
    raw = await c.req.json();
  } catch {
    return { ok: false, detail: "malformed_json" };
  }
  const parsed = schema.safeParse(raw);
  if (!parsed.success) {
    return { ok: false, detail: "validation_failed" };
  }
  return { ok: true, data: parsed.data };
}

export function createDemoRoutes(): Hono {
  const demo = new Hono();

  demo.get("/users/search", (c) => {
    const query = (c.req.query("q") ?? "").trim().toLowerCase();
    const results = query
      ? FIXTURE_USERS.filter((u) => u.username.toLowerCase().includes(query))
      : FIXTURE_USERS;
    return c.json({ query, results });
  });

  demo.post("/auth/login", async (c) => {
    const parsed = await parseJsonWithSchema(c, LoginSchema);
    if (!parsed.ok) {
      return c.json({ error: parsed.detail }, 400);
    }
    return c.json({ ok: true, username: parsed.data.username });
  });

  demo.post("/orders", async (c) => {
    const parsed = await parseJsonWithSchema(c, OrderSchema);
    if (!parsed.ok) {
      return c.json({ error: parsed.detail }, 400);
    }
    return c.json(
      { ok: true, orderId: parsed.data.orderId, itemCount: parsed.data.items.length },
      201,
    );
  });

  demo.post("/comments", async (c) => {
    const parsed = await parseJsonWithSchema(c, CommentSchema);
    if (!parsed.ok) {
      return c.json({ error: parsed.detail }, 400);
    }
    return c.json(
      { ok: true, author: parsed.data.author, length: parsed.data.comment.length },
      201,
    );
  });

  demo.all("/v1/*", async (c) => {
    const rawBody = await c.req.text();
    let bodyParsed: unknown = null;
    const trimmed = rawBody.trim();
    if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
      try {
        bodyParsed = JSON.parse(trimmed);
      } catch {
        bodyParsed = rawBody;
      }
    } else if (rawBody.length > 0) {
      bodyParsed = rawBody;
    }

    return c.json({
      ok: true,
      method: c.req.method,
      path: c.req.path,
      query: c.req.query(),
      bodyParsed,
    });
  });

  return demo;
}
