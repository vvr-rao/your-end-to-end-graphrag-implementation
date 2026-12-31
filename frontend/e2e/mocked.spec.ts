// The UI against invented CHAT and INGESTION answers: every screen, review gate
// and error action, without a server. What the servers really do is tested in
// backend/tests and in live.spec.ts.
import { expect, test, type Page, type Route } from "@playwright/test";

const CHAT = "http://localhost:8000";
const INGEST = "http://localhost:8100";
const TOKEN = "e2e-token";
const CORS = {
  "Access-Control-Allow-Origin": "http://localhost:4173",
  "Access-Control-Allow-Credentials": "true",
  "Access-Control-Allow-Headers": "authorization,content-type",
  "Access-Control-Allow-Methods": "GET,POST,PUT,DELETE,OPTIONS",
};

type Handler = (route: Route, url: URL, body: unknown) => unknown;
interface Mock {
  deployment: "local" | "render";
  ingestion: boolean;
  calls: { method: string; path: string; body: unknown }[];
  chat: Record<string, Handler>;
  ingest: Record<string, Handler>;
}

const setting = (key: string, section: string, extra: Record<string, unknown> = {}) => ({
  key,
  group: "chat",
  kind: "integer",
  label: key,
  help: "help",
  options: [],
  min: 0,
  max: 10,
  default: 2,
  value: null,
  changed: false,
  section,
  ...extra,
});

function json(route: Route, data: unknown, status = 200) {
  return route.fulfill({ status, headers: { ...CORS, "content-type": "application/json" }, body: JSON.stringify(data) });
}

const MEASURED_ON = "Measured on a 2-document example (examples/live-small) on one account.";
const KEY_FIX = "Keys are set in .env, never here. After changing .env, run `docker compose up -d`, then press Check again.";
const PRESETS = [
  { name: "anthropic", title: "Anthropic Claude (OpenAI for embeddings)", text: "Every step runs on Claude.", cost: "About 3 times.",
    speed: "Fast.", gpu: false, recommended: false, keys: ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"], optional_keys: [], providers: ["Anthropic", "OpenAI"],
    measured: { usd: 1.79, expand_seconds: 243, test: "3 of 3" } },
  { name: "configured", title: "Your own models file", text: "config/models.yaml as it is.", cost: "Depends.", speed: "Depends.",
    gpu: null, recommended: false, keys: ["OPENAI_API_KEY"], optional_keys: [], providers: ["OpenAI"] },
  { name: "openai", title: "OpenAI only (recommended)", text: "Every step runs on OpenAI.", cost: "Low.", speed: "Fast.",
    gpu: false, recommended: true, keys: ["OPENAI_API_KEY"], optional_keys: [], providers: ["OpenAI"],
    measured: { usd: 0.61, expand_seconds: 303, test: "3 of 3" } },
];
const OK_KEY = { provider: "openai", status: "ok", message: "OpenAI: the key works.", models: ["gpt-6-luna"], not_offered: [],
  checked_at: "2026-12-27T10:00:00Z" };

async function mock(page: Page, over: Partial<Mock> = {}): Promise<Mock> {
  const m: Mock = { deployment: "local", ingestion: true, calls: [], chat: {}, ingest: {}, ...over };
  const serve = (base: string, table: () => Record<string, Handler>, defaults: Record<string, Handler>) =>
    page.route(`${base}/**`, async (route) => {
      const req = route.request();
      if (req.method() === "OPTIONS") return route.fulfill({ status: 204, headers: CORS });
      const url = new URL(req.url());
      let body: unknown = null;
      try {
        body = req.postDataJSON();
      } catch {
        body = req.postData();
      }
      m.calls.push({ method: req.method(), path: url.pathname, body });
      if (url.pathname === "/health") {
        if (base === INGEST && !m.ingestion) return route.abort("connectionrefused");
        const own = table()["GET /health"];
        if (!own) return json(route, { status: "ok", service: base === INGEST ? "ingestion" : "chat" });
        const out = await own(route, url, body);
        return out === undefined ? undefined : json(route, out);
      }
      if (req.headers()["authorization"] !== `Bearer ${TOKEN}`) {
        return json(route, { detail: "Missing or invalid bearer token." }, 401);
      }
      const key = `${req.method()} ${url.pathname}`;
      const handler = table()[key] ?? defaults[key] ?? Object.entries({ ...defaults, ...table() }).find(([k]) =>
        new RegExp(`^${k.replace(/\{[^}]+\}/g, "[^/]+")}$`).test(key))?.[1];
      if (!handler) return json(route, { detail: `not mocked: ${key}` }, 404);
      const out = await handler(route, url, body);
      if (out !== undefined) return json(route, out);
    });
  await serve(CHAT, () => m.chat, {
    "GET /auth/check": () => ({ ok: true, deployment: m.deployment }),
    "GET /settings": () => ({
      deployment: m.deployment,
      note: "Anyone with the shared token can change these settings.",
      settings: [setting("chat.hops", "Questions"), setting("profile.name", "Profile", { kind: "text", default: null })],
    }),
    "PUT /settings": (_r, _u, body) => ({
      note: "Anyone with the shared token can change these settings.",
      settings: [setting("chat.hops", "Questions", { value: (body as { values: Record<string, unknown> }).values["chat.hops"], changed: true })],
    }),
    "GET /conversations": () => [],
  });
  await serve(INGEST, () => m.ingest, {
    "GET /info": () => ({ deployment: "local", roots: { documents: "/data/documents", tables: "/data/tables" }, tables_separate: true, keys_set: ["OPENAI_API_KEY"], presets: ["configured"] }),
    "GET /settings": () => ({
      note: "A run keeps the settings it started with.",
      settings: [
        setting("ingestion.keep_ontology", "Ontology", { group: "ingestion", kind: "ontology", default: null }),
        setting("ingestion.test_documents", "Test", { group: "ingestion", default: 5, max: 50 }),
      ],
    }),
    "GET /ontologies": () => [{ name: "v20261201T000000Z-expand-only", sha256: "abc" }],
    "GET /folders": (_r, url) => ({
      root: url.searchParams.get("root"),
      path: url.searchParams.get("path") ?? "",
      folders: url.searchParams.get("path") ? [] : [{ name: "reports", outside: false }, { name: "elsewhere", outside: true }],
      files: { pdf: 2, txt: 1, tables: 1, other: 0 },
    }),
    "GET /runs": () => [],
    "GET /testsets": () => ({ root: "/app/eval_questions/testsets", testsets: [] }),
    // A preset was chosen before (the first-visit choice has its own test).
    "GET /presets": () => ({ chosen: "openai", recommended: "openai", measured_on: MEASURED_ON, presets: PRESETS }),
    "GET /keys": () => ({ preset: "openai", checks: [OK_KEY], fix: KEY_FIX }),
    "POST /keys/check": () => ({ preset: "openai", checks: [OK_KEY], fix: KEY_FIX }),
    "GET /server/check": () => ({ state: "no_address", checked_at: "2026-12-28T00:00:00Z",
      fix: "No server is set. In Supabase: your project -> Connect (top of the page) -> Session pooler (port 5432) -> copy the URI" }),
  });
  return m;
}

async function withToken(page: Page) {
  await page.addInitScript((t) => localStorage.setItem("graphrag.bearer", t), TOKEN);
}

const RUN = {
  id: "2612240000abcd",
  status: "awaiting user",
  mode: "guided",
  leased: false,
  plan: {},
  state: { ontology: "/app/output_ontologies/v1" },
  stages: [
    { name: "expand-ontology", status: "completed", attempts: 1, result: null, problem: null, started_at: null, finished_at: null },
    { name: "review-expanded-ontology", status: "awaiting user", attempts: 1, result: null, problem: null, started_at: null, finished_at: null },
  ],
  events: [{ stage: "expand-ontology", kind: "done", message: "12 new classes", at: "2026-12-24T10:00:00Z" }],
  budget: { cap: 5, held: 0, uncertain: 0, uncertain_calls: 0, unknown_calls: 0, unknown_models: [] },
  costs: [{ stage: "expand-ontology", model: "gpt-x", calls: 4, usd: 0.42, unknown: false }],
  gpus: [],
  items: { eligible: 3 },
  folder: "/app/.runs/ingest/x",
  problem: { kind: "review", stage: "review-expanded-ontology", message: "Review the expanded ontology." },
};

// --- Settings, token, deployment -------------------------------------------------

test("without a token the Settings popup opens, and a good token is accepted", async ({ page }) => {
  await mock(page);
  await page.goto("/ask");
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await expect(dialog).toBeVisible();
  await dialog.getByLabel("Shared token").fill(TOKEN);
  await dialog.getByRole("button", { name: "Save and check" }).click();
  await expect(dialog.getByText("CHAT: token accepted (this computer).")).toBeVisible();
  await expect(dialog.getByText("INGESTION: token accepted.")).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Ingestion" })).toBeVisible();
  expect(await page.evaluate(() => localStorage.getItem("graphrag.bearer"))).toBe(TOKEN);
});

test("a wrong token is reported as refused, not as a network failure", async ({ page }) => {
  await mock(page);
  await page.goto("/ask");
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByLabel("Shared token").fill("wrong");
  await dialog.getByRole("button", { name: "Save and check" }).click();
  await expect(dialog.getByText("CHAT: The token was refused. Check it in Settings.")).toBeVisible();
  await expect(dialog.getByText(/Failed to fetch|cannot be reached/)).toHaveCount(0);
});

test("CHAT and ingestion settings are saved and restored to their defaults", async ({ page }) => {
  const m = await mock(page);
  await withToken(page);
  await page.goto("/ask");
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await expect(dialog.getByText("Anyone with the shared token can change these settings.")).toBeVisible();
  await dialog.locator("#setting-chat\\.hops").fill("3");
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  await expect(dialog.getByText("Saved.")).toBeVisible();
  expect(m.calls.find((c) => c.method === "PUT" && c.path === "/settings")?.body).toEqual({ values: { "chat.hops": 3 } });
  await dialog.getByRole("button", { name: "Restore all defaults" }).click();
  expect(m.calls.filter((c) => c.method === "PUT").at(-1)?.body).toEqual({ values: { "chat.hops": null } });
  await dialog.getByRole("button", { name: "Ingestion" }).click();
  await expect(dialog.getByText("Keep this ontology")).toHaveCount(0); // label is the key in this mock
  await expect(dialog.locator("#setting-ingestion\\.keep_ontology")).toBeVisible();
});

test("on Render there is no INGESTION tab and no ingestion settings", async ({ page }) => {
  await mock(page, { deployment: "render", ingestion: false });
  await withToken(page);
  await page.goto("/ask");
  await expect(page.getByRole("link", { name: "CHAT", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "INGESTION" })).toHaveCount(0);
  await page.getByRole("button", { name: /Settings/ }).click();
  await expect(page.getByRole("dialog").getByRole("button", { name: "Ingestion" })).toHaveCount(0);
  await page.goto("/ingest");
  await expect(page.getByText(/INGESTION does not run on Render/)).toBeVisible();
});

const REFUSED = "will not start: BEARER_TOKEN is not set in .env. Make one: run `python3 scripts/new_token.py`. Then run `docker compose up -d`.";

test("a weak token: the browser says why CHAT and INGESTION do not start, and what to run", async ({ page }) => {
  const refuse = (who: string) => (route: Route) => {
    void json(route, { status: "not started", service: who, detail: `${who} ${REFUSED}` }, 503);
  };
  await mock(page, { chat: { "GET /health": refuse("CHAT") }, ingest: { "GET /health": refuse("INGESTION") } });
  await page.goto("/ask"); // no token in this browser yet: the reason shows all the same
  await expect(page.getByRole("alert").filter({ hasText: "CHAT is not running" })).toContainText("BEARER_TOKEN is not set");
  await expect(page.getByRole("alert").filter({ hasText: "INGESTION is not running" })).toContainText("docker compose up -d");
});

test("CHAT gives no answer: what to run, and that the port may be in use", async ({ page }) => {
  await mock(page, { chat: { "GET /health": (route) => void route.abort("connectionrefused") } });
  await withToken(page);
  await page.goto("/ask");
  const alert = page.getByRole("alert").filter({ hasText: "CHAT is not running" });
  await expect(alert).toContainText("Nothing answers at http://localhost:8000");
  await expect(alert).toContainText("port is already allocated");
  await expect(alert).toContainText("python3 scripts/setup.py");
});

test("a missing key is named, with where to put it", async ({ page }) => {
  await mock(page, { chat: { "GET /auth/check": () => ({ ok: true, deployment: "local", missing_keys: ["OPENAI_API_KEY"] }) } });
  await withToken(page);
  await page.goto("/ask");
  await expect(page.getByRole("alert")).toContainText("OPENAI_API_KEY is not set");
  await expect(page.getByRole("alert")).toContainText("docker compose up -d");
});

test("two copies of YEGI: the browser says which one answers", async ({ page }) => {
  await mock(page, {
    chat: { "GET /health": () => ({ status: "ok", stack: "first-copy" }) },
    ingest: { "GET /health": () => ({ status: "ok", stack: "second-copy" }) },
  });
  await withToken(page);
  await page.goto("/ask");
  const alert = page.getByRole("alert").filter({ hasText: "Two copies of YEGI are running" });
  await expect(alert).toContainText("docker compose -p first-copy stop");
});

test("everything runs: no start problem is shown", async ({ page }) => {
  await mock(page);
  await withToken(page);
  await page.goto("/ask");
  await expect(page.getByText("this computer", { exact: true })).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("CHAT only (no INGESTION service): the tab is hidden", async ({ page }) => {
  await mock(page, { ingestion: false });
  await withToken(page);
  await page.goto("/ask");
  await expect(page.getByText("CHAT only")).toBeVisible();
  await expect(page.getByRole("link", { name: "INGESTION" })).toHaveCount(0);
});

test("the Render wake-up note appears only for a backend on onrender.com", async ({ page }) => {
  for (const [base, render] of [["https://backend-test.onrender.com", true], [CHAT, false]] as const) {
    const ctx = await page.context().browser()!.newContext();
    const p = await ctx.newPage();
    await mock(p);
    await p.route("https://backend-test.onrender.com/**", (r) =>
      r.request().method() === "OPTIONS" ? r.fulfill({ status: 204, headers: CORS }) : new Promise(() => {}));
    await p.route(`${CHAT}/conversations`, (r) =>
      r.request().method() === "POST" ? new Promise(() => {}) : r.fallback());
    await p.addInitScript(([t, b]) => {
      localStorage.setItem("graphrag.bearer", t);
      localStorage.setItem("graphrag.apiBase", b);
    }, [TOKEN, base]);
    await p.goto("/ask");
    await p.getByRole("textbox").first().fill("What is in the corpus?");
    await p.getByRole("button", { name: "Ask", exact: true }).click();
    await p.waitForTimeout(6000);
    const text = await p.locator("main").innerText();
    expect(text.includes("Render"), `${base}: ${text}`).toBe(render);
    if (!render) expect(text).toContain("Answers can take up to a minute.");
    await ctx.close();
  }
});

// --- INGESTION: new runs ----------------------------------------------------------------

test("CHOOSE FOR ME: the plan, then the spending limit is required before Start", async ({ page }) => {
  const m = await mock(page);
  m.ingest["POST /plan"] = () => ({
    plan: { files_count: 3, ontology_mode: "expand-only" },
    stages: ["merge", "review-merged-ontology", "expand-ontology"],
    decisions: [{ choice: "ontology_mode", value: "expand-only", source: "rule", why: "5 or fewer documents" }],
    estimate_lines: ["Estimated cost: $0.61 (between $0.40 and $0.90)"],
    warnings: [],
    readiness: ["Memory: fits"],
    not_used: [{ path: "notes.docx", reason: "unsupported" }],
    saved_limit: 7,
  });
  m.ingest["POST /runs"] = () => ({ run: "2612240000abcd" });
  m.ingest["GET /runs/{id}"] = () => ({ ...RUN, status: "running", problem: null });
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByRole("button", { name: "reports" }).first().click();
  await page.getByRole("button", { name: "Make the plan" }).click();
  const plan = page.getByRole("region", { name: "Plan" });
  await expect(plan.getByText("3 files to read.")).toBeVisible();
  await expect(plan.getByText("Estimated cost: $0.61 (between $0.40 and $0.90)")).toBeVisible();
  await expect(plan.getByText("automatic", { exact: true })).toBeVisible(); // where the choice came from
  const startButton = plan.getByRole("button", { name: "Start" });
  await expect(startButton).toBeDisabled(); // no default limit
  await expect(plan.getByLabel("The most this run may cost (USD)")).toHaveValue("");
  await plan.getByRole("button", { name: "Use $7 (saved)" }).click();
  await expect(startButton).toBeEnabled();
  await startButton.click();
  await expect(page).toHaveURL(/\/ingest\/runs\/2612240000abcd/);
  const start = m.calls.find((c) => c.path === "/runs" && c.method === "POST")!.body as Record<string, unknown>;
  expect(start).toMatchObject({ mode: "choose-for-me", documents: "reports", max_cost_usd: 7, ontology: "core" });
  expect(start.no_cost_limit).toBeUndefined();
});

test("GUIDED: open questions are asked, and No limit is possible", async ({ page }) => {
  const m = await mock(page);
  let asked = 0;
  m.ingest["POST /plan"] = (_r, _u, body) => {
    asked += 1;
    const b = body as Record<string, unknown>;
    if (!b.ontology_mode) {
      return { questions: [{ key: "ontology_mode", flag: "--ontology-mode", text: "What should happen to the ontology?\n  keep ...", options: ["keep", "expand-only", "prune-expand"] }] };
    }
    return { plan: { files_count: 3 }, stages: ["x"], decisions: [{ choice: "ontology_mode", value: b.ontology_mode, source: "this run", why: "chosen by the user" }], estimate_lines: [], saved_limit: null };
  };
  m.ingest["POST /runs"] = () => ({ run: "2612240000abcd" });
  m.ingest["GET /runs/{id}"] = () => RUN;
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByRole("radio", { name: "GUIDED" }).click();
  await page.getByRole("button", { name: "Make the plan" }).click();
  const questions = page.getByRole("region", { name: "Questions" });
  await expect(questions.getByText("What should happen to the ontology?")).toBeVisible();
  await questions.getByRole("combobox").selectOption("prune-expand");
  await page.getByRole("button", { name: /Make the plan/ }).click();
  const plan = page.getByRole("region", { name: "Plan" });
  await expect(plan.getByText("this run", { exact: true })).toBeVisible();
  await plan.getByLabel("No limit").check();
  await plan.getByRole("button", { name: "Start" }).click();
  expect(asked).toBe(2);
  expect(m.calls.find((c) => c.path === "/runs" && c.method === "POST")!.body).toMatchObject({ mode: "guided", ontology_mode: "prune-expand", no_cost_limit: true });
});

test("a link that leads outside the attached folder cannot be chosen", async ({ page }) => {
  await mock(page);
  await withToken(page);
  await page.goto("/ingest/new");
  await expect(page.getByRole("button", { name: /elsewhere/ })).toBeDisabled();
});

// --- INGESTION: review gates and error actions ---------------------------------------------

async function runPage(page: Page, run: Record<string, unknown>) {
  const m = await mock(page);
  m.ingest["GET /runs/{id}"] = () => run;
  m.ingest["POST /runs/{id}/{action}"] = () => ({ started: true });
  m.ingest["GET /runs/{id}/ontology"] = () => ({
    folder: "v1", total: 3, new: 1, matching: 2,
    classes: [
      { iri: "https://x#A", label: "Follow-up visit", new: true, comment: "", parents: [{ iri: "https://x#B", label: "Visit" }] },
      { iri: "https://x#B", label: "Visit", new: false, comment: "", parents: [] },
    ],
  });
  m.ingest["POST /runs/{id}/ontology/edits"] = (_r, _u, body) => ({ folder: "v2", changes: (body as { edits: unknown[] }).edits.map(() => "x") });
  await withToken(page);
  await page.goto(`/ingest/runs/${run.id}`);
  return m;
}

const actions = (m: Mock) => m.calls.filter((c) => c.method === "POST" && /\/runs\/[^/]+\/[a-z-]+$/.test(c.path));

test("an ontology review waits until it is approved, with the three edits", async ({ page }) => {
  const m = await runPage(page, RUN);
  const gate = page.getByRole("region", { name: "Waiting for you" });
  await expect(gate.getByText("Review the expanded ontology.")).toBeVisible();
  expect(actions(m)).toHaveLength(0); // nothing goes on by itself
  const review = gate.getByLabel("Ontology review");
  const row = review.locator("li", { hasText: "Follow-up visit" });
  await row.getByRole("button", { name: "Rename" }).click();
  await row.getByLabel("New label").fill("Follow-up");
  await row.getByRole("button", { name: "OK" }).click();
  await row.getByRole("button", { name: "Move" }).click();
  await row.getByLabel("New parent").selectOption({ label: "Visit" });
  await row.getByRole("button", { name: "OK" }).click();
  await review.locator("li", { hasText: "Visit" }).last().getByRole("button", { name: "Reject" }).click();
  await review.getByRole("button", { name: "Apply the changes" }).click();
  await expect(review.getByText(/new version v2/)).toBeVisible();
  const edits = m.calls.find((c) => c.path.endsWith("/ontology/edits"))!.body as { edits: { op: string }[] };
  expect(edits.edits.map((e) => e.op).sort()).toEqual(["move", "reject", "rename"]);
  await gate.getByRole("button", { name: "Approve" }).click();
  expect(actions(m).map((c) => c.path)).toEqual([`/runs/${RUN.id}/approve`]);
});

test("a test review can be rejected: it runs again", async ({ page }) => {
  const m = await runPage(page, { ...RUN, problem: { kind: "review", stage: "review-test", message: "Check the test." } });
  page.once("dialog", (d) => d.accept());
  await page.getByRole("button", { name: "Reject the test" }).click();
  expect(actions(m).map((c) => c.path)).toEqual([`/runs/${RUN.id}/reject-test`]);
});

test("a GPU rental needs its own approval", async ({ page }) => {
  const m = await runPage(page, { ...RUN, problem: { kind: "gpu", stage: "expand-ontology", message: "Rent 2x H200 on Modal at $9.98/h? Most it can cost: $10.81." } });
  await expect(page.getByText(/Most it can cost: \$10.81/)).toBeVisible();
  await page.getByRole("button", { name: "Approve this GPU rental" }).click();
  expect(actions(m)[0]).toMatchObject({ path: `/runs/${RUN.id}/approve`, body: { unprotected: false } });
});

test("a paused run is continued, with a new limit and the folder check", async ({ page }) => {
  const m = await runPage(page, { ...RUN, status: "paused", problem: { kind: "source", message: "The folder is on another device." } });
  await page.getByLabel("New limit (USD, optional)").fill("12");
  await page.getByLabel(/attached again/).check();
  await page.getByRole("button", { name: "Continue" }).click();
  expect(actions(m)[0]).toMatchObject({ path: `/runs/${RUN.id}/resume`, body: { max_cost_usd: 12, accept_folder: true } });
});

test("uncertain charges are resolved, and an error is shown with its reason", async ({ page }) => {
  const m = await runPage(page, {
    ...RUN, status: "failed", problem: { kind: "error", message: "The command ended with an error: boom" },
    budget: { ...RUN.budget, uncertain: 0.03, uncertain_calls: 2 },
  });
  m.ingest["POST /runs/{id}/{action}"] = (route) => json(route, { detail: "Run is busy." }, 409);
  await expect(page.getByText("The command ended with an error: boom")).toBeVisible();
  await page.getByRole("button", { name: "Not charged" }).click();
  await expect(page.getByText("Run is busy.")).toBeVisible();
  expect(actions(m)[0]).toMatchObject({ path: `/runs/${RUN.id}/resolve`, body: { charged: false } });
});

test("closing the browser changes nothing: the run is found again", async ({ page, context }) => {
  await runPage(page, RUN);
  await expect(page.getByText("Review the expanded ontology.")).toBeVisible();
  await page.close();
  const again = await context.newPage();
  await mock(again).then((m) => {
    m.ingest["GET /runs/{id}"] = () => RUN;
    m.ingest["GET /runs"] = () => [RUN];
  });
  await again.goto("/ingest");
  await again.getByText(RUN.id).click();
  await expect(again.getByText("Review the expanded ontology.")).toBeVisible();
});

const DOCUMENTS = {
  documents: [
    { iri: "doc:1", title: "Annual report", status: "ACTIVE", version: 1, created_at: "2026-12-24T00:00:00Z", chunks: 12 },
    { iri: "doc:2", title: "Old note", status: "DELETED", version: 1, created_at: "2026-12-20T00:00:00Z", chunks: 3 },
  ],
  not_read: [{ path: "scan.pdf", status: "unreadable", reason: "no text layer" }],
  last_run: "r1",
  last_run_folders: { documents: "reports", tables: null },
  run_unfinished: null,
};

const impact = (hard: boolean) => ({
  iri: "doc:1", title: "Annual report", status: "ACTIVE", mode: hard ? "HARD" : "SOFT", chunks: 12,
  artifacts_only_here: 4, artifacts_shared: 2, tables: 0, entities_removed: 3, entities_kept: 5,
  entities_kept_by: { named_elsewhere: 5 }, relationships_removed: 1, relationships_kept: 2,
  effects: hard
    ? ["12 passages are deleted.", "It cannot be restored: adding the file again processes it again (paid)."]
    : ["12 passages are no longer used in answers.", "Restore brings everything back, at no cost."],
});

test("a deletion shows what it changes first; the file itself is not touched", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /documents"] = () => DOCUMENTS;
  m.ingest["GET /documents/{iri}/impact"] = (_r, url) => impact(url.searchParams.get("hard") === "true");
  m.ingest["DELETE /documents/{iri}"] = () => ({ output: "ok" });
  await withToken(page);
  await page.goto("/ingest/documents");
  await expect(page.getByText("scan.pdf — unreadable: no text layer")).toBeVisible();
  const row = page.locator("tr", { hasText: "Annual report" });
  await row.getByRole("button", { name: "Delete for good…" }).click();
  const preview = page.getByRole("region", { name: "What the deletion changes" });
  await expect(preview.getByText("It cannot be restored: adding the file again processes it again (paid).")).toBeVisible();
  // Permanent: the button works only after the box is ticked.
  await expect(preview.getByRole("button", { name: "Delete for good" })).toBeDisabled();
  await preview.getByLabel("I understand that this deletes it for good").check();
  await expect(preview.getByRole("button", { name: "Delete for good" })).toBeEnabled();
  await expect(preview.getByText("The file itself is not touched.")).toBeVisible();
  const counts = preview.getByRole("table", { name: "Entities and relationships" });
  await expect(counts.getByRole("row", { name: "Entities 3 5" })).toBeVisible(); // removed, kept
  expect(m.calls.some((c) => c.method === "DELETE")).toBe(false); // nothing deleted by looking
  await preview.getByRole("button", { name: "Keep it" }).click();
  await expect(preview).toBeHidden();
  await row.getByRole("button", { name: "Remove" }).click();
  await expect(preview.getByText("Restore brings everything back, at no cost.")).toBeVisible();
  await preview.getByRole("button", { name: "Remove" }).click();
  await expect(page.getByText("Removed Annual report.")).toBeVisible();
  expect(m.calls.filter((c) => c.method === "DELETE").map((c) => c.path)).toEqual(["/documents/doc%3A1"]);
});

test("a removed document is restored, and failed ones are reprocessed in a new run", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /documents"] = () => DOCUMENTS;
  m.ingest["POST /documents/{iri}/restore"] = () => ({ title: "Old note", action: "restored" });
  await withToken(page);
  await page.goto("/ingest/documents");
  await page.locator("tr", { hasText: "Old note" }).getByRole("button", { name: "Restore" }).click();
  await expect(page.getByText("Restored Old note.")).toBeVisible();
  expect(m.calls.find((c) => c.method === "POST")?.path).toBe("/documents/doc%3A2/restore");
  await page.getByRole("link", { name: "Reprocess failed" }).click();
  await expect(page).toHaveURL(/\/ingest\/new\?documents=reports/);
  m.ingest["POST /plan"] = () => ({ plan: { files_count: 1 }, stages: [], decisions: [], estimate_lines: [], warnings: [], readiness: [], not_used: [] });
  await page.getByRole("button", { name: "Make the plan" }).click();
  const plan = m.calls.find((c) => c.path === "/plan")!.body as Record<string, unknown>;
  expect(plan).toMatchObject({ documents: "reports", tables: null }); // the last run's folder
});

test("a test set is chosen for the run, and its results are shown on the run's page", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /testsets"] = () => ({
    root: "/data/documents",
    testsets: [{ path: "sets/drugs.json", name: "drugs", questions: 2, with_gold_documents: 2, with_answers: 1, use_structured_data: false }],
  });
  m.ingest["POST /plan"] = () => ({ plan: { files_count: 3 }, stages: ["eval-questions"], decisions: [], estimate_lines: [], warnings: [], readiness: [], not_used: [] });
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByRole("button", { name: "reports" }).first().click();
  await page.getByLabel("Test set").selectOption("sets/drugs.json");
  await page.getByRole("button", { name: "Make the plan" }).click();
  expect((m.calls.find((c) => c.path === "/plan")!.body as Record<string, unknown>).testset).toBe("sets/drugs.json");

  const done = {
    ...RUN, status: "completed", problem: null, plan: { testset: "/data/documents/sets/drugs.json" },
    stages: [{ name: "eval-questions", status: "completed", attempts: 1, result: null, problem: null, started_at: null, finished_at: null }],
  };
  m.ingest["GET /runs/{id}"] = () => done;
  m.ingest["GET /runs/{id}/evaluation"] = () => ({
    testset: "drugs.json",
    summary: { questions: 2, k: 10, cost_usd: 0.04, retrieval: { "recall@10": 0.5 }, answers: { answer_in_reply: 1 } },
    questions: [
      { id: "q1", question: "What does zelorin cause?", answer: "Headache [1].", recall: 1, gold_missed: [], answer_in_reply: 1, answer_found: 1, cost_usd: 0.02, seconds: 3 },
      { id: "q2", question: "Who makes zelorin?", answer: "Not in the documents.", recall: 0, gold_missed: ["b.txt"], answer_in_reply: null, answer_found: null, cost_usd: 0.02, seconds: 2 },
    ],
  });
  await page.goto(`/ingest/runs/${RUN.id}`);
  const results = page.getByRole("region", { name: "Evaluation" });
  await expect(results.getByText("Evaluation: drugs.json")).toBeVisible();
  await expect(results.getByText("50%")).toBeVisible();
  await results.getByText("Each question").click();
  await expect(results.getByText("Headache [1].")).toBeVisible();
});

test("the subset review lists the chosen documents and the saving", async ({ page }) => {
  const m = await runPage(page, { ...RUN, problem: { kind: "review", stage: "review-subset", message: "Review the subset." } });
  m.ingest["GET /runs/{id}/review"] = () => ({
    kind: "subset", documents: 6, outlier_sigma: 2,
    chosen: [{ path: "d0.txt", type: "label", reasons: ["cluster-representative"] }, { path: "d5.txt", type: "paper", reasons: ["outlier"] }],
    left_out: [{ path: "d1.txt", type: "label", distance_to_nearest_chosen: 0.1 }],
    by_reason: { "cluster-representative": 1, outlier: 1 },
    clustering: { verdict: "weak", meaning: "groups overlap", advice: "Try a lower cutoff." },
    saving: { ontology_all_documents_usd: 4, ontology_chosen_usd: 1.5, saves_usd: 2.5, chosen_share_of_tokens: 0.375, time: "not estimated" },
  });
  await page.reload();
  const subset = page.getByRole("region", { name: "The chosen subset" });
  await expect(subset.getByText(/2 of 6 documents are chosen/)).toBeVisible();
  await expect(subset.getByText(/so about \$2\.50 less/)).toBeVisible();
  await expect(subset.getByRole("cell", { name: "unlike the others (outlier)" })).toBeVisible(); // the reason per document
  expect(actions(m)).toHaveLength(0);
});

test("the test review shows its cost and the rest of the run estimated again", async ({ page }) => {
  const m = await runPage(page, { ...RUN, problem: { kind: "review", stage: "review-test", message: "Check the test." } });
  m.ingest["GET /runs/{id}/review"] = () => ({
    kind: "test", documents: ["a.pdf", "b.txt"], test_spent_usd: 2.5, test_estimate_usd: 1.5, rest_estimate_usd: 17,
    rest_revised_usd: 27, scaled_steps: [{ step: "extract-entities", factor: 2 }], spent_usd: 2.5,
    projected_total_usd: 29.5, limit_usd: 20, unknown_prices: [],
  });
  await page.reload();
  const test_ = page.getByRole("region", { name: "The test run" });
  await expect(test_.getByText(/cost \$2\.50 \(estimated \$1\.50\)/)).toBeVisible();
  await expect(test_.getByText(/about \$27\.00 \(before the test: \$17\.00\)/)).toBeVisible();
  await expect(test_.getByText(/more than the limit/)).toBeVisible();
});

test("GUIDED choices explain what each option buys and costs", async ({ page }) => {
  await mock(page);
  await withToken(page);
  await page.goto("/ingest/new");
  await expect(page.getByText("What each option buys and costs")).toHaveCount(0); // CHOOSE FOR ME asks nothing
  await page.getByRole("radio", { name: "GUIDED" }).click();
  const more = page.getByText("What each option buys and costs");
  await expect(more).toHaveCount(4); // ontology, documents for new classes, PDF tables, financial
  await more.first().click();
  await expect(page.getByRole("cell", { name: "Expand-only" })).toBeVisible();
  await expect(page.getByText(/From the .*run-prune-expand/).first()).toBeVisible();
});

test("costs show the tokens per step and model, with the cached part", async ({ page }) => {
  await runPage(page, {
    ...RUN,
    costs: [
      { stage: "expand-ontology", model: "gpt-x", calls: 4, usd: 0.42, unknown: false, input_tokens: 12000, output_tokens: 3000, cached_tokens: 8000, cached_unknown: false },
      { stage: "summarize", model: "gpt-y", calls: 1, usd: 0.01, unknown: false, input_tokens: 100, output_tokens: 10, cached_tokens: null, cached_unknown: true },
    ],
  });
  await page.getByText("By step and model").click();
  const table = page.getByRole("table", { name: "Costs and tokens by step and model" });
  await expect(table.getByText("12,000")).toBeVisible();
  await expect(table.getByText("8,000")).toBeVisible();
  await expect(table.getByText("not recorded")).toBeVisible();
});

// --- M7c: table metadata review, data tables, uploads ----------------------------------

const MD = "# Table `prices`\n\n## Description\n\nCommodity prices.\n";

test("the table metadata review: a file is edited, saved, then approved with its check", async ({ page }) => {
  const saved: string[] = [];
  const m = await runPage(page, { ...RUN, problem: { kind: "review", stage: "review-table-metadata", message: "Check the table metadata." } });
  m.ingest["GET /runs/{id}/table-metadata"] = () => ({
    folder: "/app/.runs/ingest/x/table-metadata",
    files: [{ name: "prices.md", table: "prices", changed: saved.length > 0, text: saved.at(-1) ?? MD }],
  });
  m.ingest["PUT /runs/{id}/table-metadata/{name}"] = (_r, _u, body) => {
    saved.push((body as { text: string }).text);
    return { name: "prices.md", size: 10 };
  };
  await page.reload();
  const gate = page.getByRole("region", { name: "Waiting for you" });
  const review = gate.getByRole("region", { name: "Table metadata review" });
  await review.getByRole("button", { name: "Open" }).click();
  const box = review.getByLabel("Metadata of prices");
  await expect(box).toHaveValue(MD);
  await box.fill(MD.replace("Commodity prices.", "Monthly commodity prices."));
  await review.getByRole("button", { name: "Save" }).click();
  await expect(review.getByText(/Saved prices.md/)).toBeVisible();
  await expect(review.getByText("changed")).toBeVisible();
  expect(saved).toEqual([MD.replace("Commodity prices.", "Monthly commodity prices.")]);
  expect(actions(m)).toHaveLength(0); // saving approves nothing
  await gate.getByLabel("Check and apply my changes to the table metadata").check();
  await gate.getByRole("button", { name: "Approve" }).click();
  const approve = actions(m).find((c) => c.path.endsWith("/approve"))!;
  expect((approve.body as { apply_edits: boolean }).apply_edits).toBe(true);
});

test("data tables: the metadata is shown, and a deletion says what it changes first", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /documents"] = () => ({ ...DOCUMENTS, run_unfinished: null });
  let tables = [{ name: "prices", source: "worldbank/prices.csv", rows: 58822, columns: 6, queries: 9,
                  description: "Commodity prices.", loaded: true, created_at: null }];
  m.ingest["GET /tables"] = () => ({ tables });
  m.ingest["GET /tables/{name}/metadata"] = (route) =>
    route.fulfill({ status: 200, headers: { ...CORS, "content-type": "text/plain" }, body: MD });
  m.ingest["GET /tables/{name}/impact"] = () => ({
    name: "prices", source: "worldbank/prices.csv", rows: 58822, queries: 9, links: { tableColumn: 4 }, saved_answers: 2,
    effects: ["The table and its 58822 rows are removed from the graph database.",
              "The file itself is not touched. Loading it again reuses the profile already made (no profiling cost)."],
  });
  m.ingest["DELETE /tables/{name}"] = () => {
    tables = [];
    return { name: "prices" };
  };
  await withToken(page);
  await page.goto("/ingest/tables");
  const row = page.locator("tr", { hasText: "prices" });
  await expect(row.getByRole("cell", { name: "58,822" })).toBeVisible();
  await row.getByRole("button", { name: "Metadata" }).click();
  await expect(page.getByRole("region", { name: "Metadata of prices" }).getByText("Commodity prices.")).toBeVisible();
  await row.getByRole("button", { name: "Delete" }).click();
  const preview = page.getByRole("region", { name: "What deleting the table changes" });
  await expect(preview.getByText(/The file itself is not touched/)).toBeVisible();
  expect(m.calls.some((c) => c.method === "DELETE")).toBe(false);
  await preview.getByRole("button", { name: "Delete the table" }).click();
  await expect(page.getByText("Deleted prices.")).toBeVisible();
  await expect(page.getByText("No data tables are loaded.")).toBeVisible();
});

test("files are uploaded to a folder, and a run reads them as uploaded files", async ({ page }) => {
  const m = await mock(page);
  const got: string[] = [];
  m.ingest["GET /uploads"] = () => ({ root: "/data/staging", largest_file: 2048 * 2 ** 20, free: 5 * 2 ** 30,
    folders: got.length ? [{ name: "batch", size: 9, files: got.map((n) => ({ name: n, size: 9 })) }] : [] });
  m.ingest["PUT /uploads/{folder}/{name}"] = (_r, url) => {
    got.push(decodeURIComponent(url.pathname.split("/").at(-1)!));
    return { folder: "batch", name: got.at(-1), size: 9 };
  };
  await withToken(page);
  await page.goto("/ingest/new");
  const panel = page.getByRole("region", { name: "Upload files" });
  await panel.getByLabel("Upload folder name").fill("batch");
  await panel.getByLabel("Files to upload").setInputFiles([
    { name: "a.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4 x") },
    { name: "b.txt", mimeType: "text/plain", buffer: Buffer.from("some text") },
  ]);
  await panel.getByRole("button", { name: "Upload", exact: true }).click();
  await expect(panel.getByText(/Uploaded 2 file\(s\) to batch/)).toBeVisible();
  expect(got).toEqual(["a.pdf", "b.txt"]);
  await page.getByRole("radiogroup", { name: "Where the documents are" }).getByLabel("uploaded files").check();
  await expect(page.getByRole("button", { name: "uploaded files" })).toBeVisible(); // the picker's top folder
  await expect.poll(() => m.calls.some((c) => c.path === "/folders" && c.method === "GET")).toBe(true);
});

// --- M7d: remaining Settings, values for one GUIDED run ---------------------------------

test("CHAT sends its keyword search and table limits with each question", async ({ page }) => {
  const m = await mock(page);
  m.chat["GET /settings"] = () => ({
    deployment: "local", note: "n",
    settings: [
      setting("chat.keyword_search", "Search", { kind: "boolean", value: false, changed: true }),
      setting("chat.structured_max_rows", "Data tables", { value: 25, changed: true }),
    ],
  });
  m.chat["POST /conversations"] = () => ({ iri: "c:1", title: "t", created_at: "2026-12-24T00:00:00Z" });
  m.chat["POST /conversations/{iri}/turns"] = () => ({ conversation_iri: "c:1", conversation_turn_id: null, turn_index: 0,
    follow_up_resolved: false, resolved_query: "q", answer: "ok", mode: "deep_research", evidence: [] });
  await withToken(page);
  await page.goto("/ask");
  await page.getByRole("textbox").first().fill("What is in the corpus?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect.poll(() => m.calls.find((c) => c.path.endsWith("/turns"))?.body).toMatchObject({
    keyword_search: false, structured_max_rows: 25 });
});

test("ingestion settings: warnings, step limits and a task's model are entered as text and choices", async ({ page }) => {
  const m = await mock(page);
  let saved: Record<string, unknown> = {};
  const list = () => [
    setting("ingestion.warn_at", "Budget", { group: "ingestion", kind: "fractions", default: [0.5, 0.8], value: saved["ingestion.warn_at"] ?? null }),
    setting("ingestion.stage_limits_usd", "Budget", { group: "ingestion", kind: "limits", default: {}, value: saved["ingestion.stage_limits_usd"] ?? null }),
    setting("models.task.entity_extract", "Models per task", { group: "ingestion", kind: "choice", default: "gpt-4o-mini",
      options: ["gpt-4.1", "gpt-4.1-mini", "gpt-4o-mini"], value: null }),
  ];
  m.ingest["GET /settings"] = () => ({ note: "n", settings: list() });
  m.ingest["PUT /settings"] = (_r, _u, body) => {
    const v = (body as { values: Record<string, unknown> }).values;
    saved = { "ingestion.warn_at": [0.25, 0.9], "ingestion.stage_limits_usd": { "extract-entities": 5 } };
    expect(v).toEqual({ "ingestion.warn_at": "0.9, 0.25", "ingestion.stage_limits_usd": "extract-entities=5",
      "models.task.entity_extract": "gpt-4.1-mini" });
    return { note: "n", settings: list() };
  };
  await withToken(page);
  await page.goto("/ingest");
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Ingestion" }).click();
  await expect(dialog.getByText("Default: 0.5, 0.8.", { exact: false })).toBeVisible();
  await dialog.locator("#setting-ingestion\\.warn_at").fill("0.9, 0.25");
  await dialog.locator("#setting-ingestion\\.stage_limits_usd").fill("extract-entities=5");
  await dialog.locator("#setting-models\\.task\\.entity_extract").selectOption("gpt-4.1-mini");
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  await expect(dialog.getByText("Saved.")).toBeVisible();
  await expect(dialog.locator("#setting-ingestion\\.warn_at")).toHaveValue("0.25, 0.9"); // as the server ordered it
  await expect(dialog.locator("#setting-ingestion\\.stage_limits_usd")).toHaveValue("extract-entities=5");
});

test("GUIDED: settings changed for one run are sent with the plan and listed in it", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /settings"] = () => ({ note: "n", settings: [
    setting("ingestion.test_documents", "Test", { group: "ingestion", default: 5, max: 50, value: 16, changed: true }),
  ] });
  m.ingest["POST /plan"] = (_r, _u, body) => ({ plan: { files_count: 3 }, stages: [], decisions: [], estimate_lines: [],
    this_run: (body as { overrides?: Record<string, unknown> }).overrides ?? {}, model_notes: [] });
  await withToken(page);
  await page.goto("/ingest/new");
  await expect(page.getByRole("region", { name: "Settings for this run" })).toHaveCount(0); // CHOOSE FOR ME: saved settings only
  await page.getByRole("radio", { name: "GUIDED" }).click();
  const own = page.getByRole("region", { name: "Settings for this run" });
  await own.getByText("Settings for this run only").click();
  await own.locator("#setting-ingestion\\.test_documents").fill("4");
  await expect(own.getByText("(1 changed)")).toBeVisible();
  await page.getByRole("button", { name: "Make the plan" }).click();
  await expect(page.getByRole("region", { name: "Values for this run" }).getByText("ingestion.test_documents: 4")).toBeVisible();
  expect(m.calls.find((c) => c.path === "/plan")!.body).toMatchObject({ mode: "guided", overrides: { "ingestion.test_documents": 4 } });
  await own.getByRole("button", { name: "Use the saved settings" }).click();
  await expect(own.getByText("(1 changed)")).toHaveCount(0);
});

// --- M7e: requests at a time --------------------------------------------------------

test("the plan lists the requests at a time of each setting and what limited it", async ({ page }) => {
  const m = await mock(page);
  m.ingest["POST /plan"] = () => ({ plan: { files_count: 3 }, stages: [], decisions: [], estimate_lines: [],
    concurrency_lines: ["class_proposal: 14 at first, limited by gpt-x TPM 2M at 70%; up to 96 while the provider says there is room (CPUs: 2)",
                        "entity_extraction: 12, limited by CPUs: 0.25"],
    not_measured: { "groq/llama": "AuthenticationError: invalid key" } });
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByRole("button", { name: "reports" }).first().click();
  await page.getByRole("button", { name: "Make the plan" }).click();
  const box = page.getByRole("region", { name: "Requests at a time" });
  await box.getByText(/Requests at a time: from your account's rate limits and this computer/).click();
  await expect(box.getByText(/class_proposal: 14 at first, limited by gpt-x TPM 2M at 70%; up to 96/)).toBeVisible();
  await expect(box.getByText("groq/llama: limits not read (AuthenticationError: invalid key); starts at 1 and rises from the provider's replies")).toBeVisible();
});

test("the run page shows the requests at a time now, and why they were lowered", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /runs/{id}"] = () => ({ ...RUN, status: "running", problem: null,
    stages: [{ name: "expand-ontology", status: "completed", attempts: 1, result: null, problem: null,
               started_at: "2026-12-26T10:00:00Z", finished_at: "2026-12-26T10:12:05Z" },
             { name: "extract-entities", status: "running", attempts: 1, result: null, problem: null,
               started_at: null, finished_at: null }],
    requests: { values: { entity_extraction: 24, dedup: 4 }, now: { stage: "extract-entities", at: 0, models: {
      "openai/gpt-x": { in_flight: 6, allowed: 9, asked: 0, start: 4, ceiling: 24, target: 30, refusals: 3, slowed: 1,
                        raised: 5, waiting_seconds: 0, reason: "the provider refused requests over its rate limit (429)",
                        measured: { entity_extract: { n: 12, seconds: 41.5, tokens_in: 9000, tokens_out: 1000 } } } } } } });
  await withToken(page);
  await page.goto(`/ingest/runs/${RUN.id}`);
  await expect(page.getByRole("region", { name: "Steps" }).getByText("12 m 05 s")).toBeVisible(); // wall time
  const box = page.getByRole("region", { name: "Requests at a time" });
  await expect(box.getByText("Most at once this computer allows in extract-entities: entity extraction 24")).toBeVisible();
  const line = box.getByText(/openai\/gpt-x: 6 waiting for a reply, up to 9 at once now \(started at 4; 70% of its limits allows 30\)/);
  await expect(line).toContainText("measured: entity_extract 41.5 s and 10,000 tokens a request");
  await expect(line).toContainText("3 refused with 429");
});

// --- M7f: model preset and keys, and the hand-check fixes -----------------------

test("first visit: a preset is chosen and confirmed before anything else; openai is selected", async ({ page }) => {
  const m = await mock(page);
  let chosen: string | null = null;
  m.ingest["GET /presets"] = () => ({ chosen, recommended: "openai", measured_on: MEASURED_ON, presets: PRESETS });
  m.ingest["PUT /settings"] = (_r, _u, body) => {
    chosen = (body as { values: Record<string, string> }).values["models.preset"];
    return { note: "n", settings: [] };
  };
  await withToken(page);
  await page.goto("/ingest");
  const dialog = page.getByRole("dialog", { name: "Choose a model preset" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("radio", { name: "OpenAI only (recommended)" })).toBeChecked();
  await expect(dialog.getByText("Your own models file")).toHaveCount(0); // for setups made by hand: Settings only
  await expect(dialog.getByLabel("Measured: anthropic")).toContainText("$1.79");
  await expect(dialog.getByLabel("Measured: anthropic")).toContainText("about 4 min");
  await expect(dialog.getByText(/2-document example/).first()).toBeVisible();
  await expect(dialog.getByText("Keys in .env: ANTHROPIC_API_KEY, OPENAI_API_KEY")).toBeVisible();
  expect(m.calls.filter((c) => c.method === "PUT")).toHaveLength(0); // selected is not chosen
  await dialog.getByRole("radio", { name: "Anthropic Claude (OpenAI for embeddings)" }).check();
  m.ingest["POST /keys/check"] = () => ({ preset: "anthropic", fix: KEY_FIX, checks: [
    { ...OK_KEY, provider: "anthropic", status: "refused", message: "Anthropic refused ANTHROPIC_API_KEY. Edit .env, run `docker compose up -d`, then press Check again." },
    OK_KEY] });
  await dialog.getByRole("button", { name: "Use this preset" }).click();
  // It stays open with each key's result and what to do.
  const keys = dialog.getByRole("region", { name: "Keys of the preset" });
  await expect(keys.getByLabel("Key anthropic")).toContainText("anthropic: refused");
  await expect(keys.getByLabel("Key openai")).toContainText("openai: OK");
  await expect(keys.getByText(/run docker compose up -d, then press Check again/)).toBeVisible();
  expect(chosen).toBe("anthropic");
  await keys.getByRole("button", { name: "Close (fix the keys later)" }).click();
  await expect(dialog).toHaveCount(0);
});

test("the preset window opens right after the token is accepted, over Settings", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /presets"] = () => ({ chosen: null, recommended: "openai", measured_on: MEASURED_ON, presets: PRESETS });
  await page.goto("/ask");
  const settings = page.getByRole("dialog", { name: "Settings" });
  await settings.getByLabel("Shared token").fill(TOKEN);
  await settings.getByRole("button", { name: "Save and check" }).click();
  await expect(page.getByRole("dialog", { name: "Choose a model preset" })).toBeVisible();
});

test("a limit below the lowest that works is said at once, and Start asks to start anyway", async ({ page }) => {
  const m = await mock(page);
  m.ingest["POST /plan"] = () => ({
    plan: { files_count: 2, table_files: ["companies.csv", "prices.csv"],
            tables_skipped: [{ path: "testset.json", reason: "a test set: its answers must not become a table CHAT can read" }] },
    stages: ["merge"], decisions: [], estimate_lines: [], warnings: [], readiness: [], not_used: [], saved_limit: null,
    lowest_limit: { usd: 3.7, why: "one class_proposal request (claude-opus-5-5) reserves $1.52 before it is sent" },
  });
  let anyway: unknown = null;
  m.ingest["POST /runs"] = (route, _u, body) => {
    if ((body as { start_anyway?: boolean }).start_anyway) {
      anyway = body;
      return { run: "2612240000abcd" };
    }
    return route.fulfill({ status: 409, headers: { ...CORS, "content-type": "application/json" },
      body: JSON.stringify({ detail: { below_lowest_limit: true, lowest: 3.7, message: "The limit $2.00 is below the lowest that works, about $3.70." } }) });
  };
  m.ingest["GET /runs/{id}"] = () => ({ ...RUN, status: "running", problem: null });
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByRole("button", { name: "reports" }).first().click();
  await page.getByRole("button", { name: "Make the plan" }).click();
  const plan = page.getByRole("region", { name: "Plan" });
  await expect(plan.getByText(/2 data tables: companies.csv, prices.csv; 1 files skipped/)).toBeVisible();
  await plan.getByLabel("The most this run may cost (USD)").fill("2");
  await expect(plan.getByLabel("Limit too low")).toContainText("about $3.70");
  await plan.getByRole("button", { name: "Start", exact: true }).click();
  await expect(plan.getByText("The limit $2.00 is below the lowest that works, about $3.70.")).toBeVisible();
  await plan.getByRole("button", { name: "Start anyway?" }).click();
  await expect(page).toHaveURL(/\/ingest\/runs\/2612240000abcd/);
  expect(anyway).toMatchObject({ start_anyway: true, max_cost_usd: 2 });
});

test("with no separate tables folder, its top cannot be the tables folder", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /info"] = () => ({ deployment: "local", roots: { documents: "/data/documents", tables: "/data/documents" },
    tables_separate: false, keys_set: ["OPENAI_API_KEY"], presets: ["openai"] });
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByText("Data tables (CSV", { exact: false }).click();
  await expect(page.getByRole("button", { name: "Make the plan" })).toBeDisabled();
  await expect(page.getByText(/not the top folder/)).toBeVisible();
});

const STALE = "This service still has the same key that was refused before. If you already changed it in .env, the container " +
  "still has the old value: run `docker compose up -d`, then press Check again (or Resume).";

test("Settings shows each key's status and checks again; the key itself is never shown", async ({ page }) => {
  const m = await mock(page);
  const fix = "Edit .env, run `docker compose up -d`, then press Check again (or Resume for a paused run).";
  let round = 0;
  const checks = () => [
    { provider: "anthropic", status: "refused", message: `Anthropic refused ANTHROPIC_API_KEY. ${fix}${round ? ` ${STALE}` : ""}`,
      models: ["claude-haiku-5-5"], not_offered: [], checked_at: "2026-12-27T10:00:00Z" },
    { provider: "groq", status: "missing", message: `Groq: GROQ_API_KEY is not set in this service. ${fix}`, models: [],
      not_offered: [], checked_at: "2026-12-27T10:00:00Z" },
    { provider: "openai", status: "no_access", message: `OpenAI accepts OPENAI_API_KEY but does not offer it gpt-6.2-sol. ${fix}`,
      models: ["gpt-6.2-sol"], not_offered: ["gpt-6.2-sol"], checked_at: "2026-12-27T10:00:00Z" },
  ];
  m.ingest["GET /keys"] = () => ({ preset: "anthropic", checks: checks(), fix: KEY_FIX });
  m.ingest["POST /keys/check"] = () => {
    round += 1;
    return { preset: "anthropic", checks: checks(), fix: KEY_FIX };
  };
  m.ingest["GET /presets"] = () => ({ chosen: "anthropic", recommended: "openai", measured_on: MEASURED_ON, presets: PRESETS });
  await withToken(page);
  await page.goto("/ingest");
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Ingestion" }).click();
  const panel = dialog.getByRole("region", { name: "Model preset and keys" });
  await expect(panel.getByText("Anthropic Claude (OpenAI for embeddings)")).toBeVisible();
  await expect(panel.getByLabel("Key anthropic")).toContainText("anthropic: refused");
  await expect(panel.getByLabel("Key groq")).toContainText("groq: missing");
  await expect(panel.getByLabel("Key openai")).toContainText("openai: no access to gpt-6.2-sol");
  await expect(panel.getByText(/docker compose up -d/).first()).toBeVisible();
  await expect(panel.getByText(/container still has the old value/)).toHaveCount(0);
  await panel.getByRole("button", { name: "Check again" }).click();
  await expect(panel.getByText(/container still has the old value/)).toBeVisible(); // refused again, unchanged
  expect(await dialog.textContent()).not.toMatch(/sk-[A-Za-z0-9]/);
});

test("Plan refuses with the reason while a key is not usable", async ({ page }) => {
  const m = await mock(page);
  m.ingest["POST /plan"] = (route) =>
    route.fulfill({ status: 409, headers: { ...CORS, "content-type": "application/json" },
      body: JSON.stringify({ detail: "The model preset's keys are not all usable:\n  OpenAI refused OPENAI_API_KEY. Edit .env, run `docker compose up -d`, then press Check again (or Resume for a paused run)." }) });
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByRole("button", { name: "reports" }).first().click();
  await page.getByRole("button", { name: "Make the plan" }).click();
  await expect(page.getByText(/OpenAI refused OPENAI_API_KEY/)).toBeVisible();
  await expect(page.getByRole("region", { name: "Plan" })).toHaveCount(0);
});

test("a saved CHAT setting applies to the next question without a reload", async ({ page }) => {
  const m = await mock(page);
  let tables: boolean | null = null;
  const list = () => [setting("chat.use_structured_data", "Data tables", { kind: "boolean", default: false, value: tables, changed: tables !== null })];
  m.chat["GET /settings"] = () => ({ deployment: "local", note: "n", settings: list() });
  m.chat["PUT /settings"] = (_r, _u, body) => {
    tables = (body as { values: Record<string, boolean> }).values["chat.use_structured_data"];
    return { deployment: "local", note: "n", settings: list() };
  };
  m.chat["POST /conversations"] = () => ({ iri: "c:1", title: "t", created_at: "2026-12-24T00:00:00Z" });
  m.chat["POST /conversations/{iri}/turns"] = () => ({ conversation_iri: "c:1", conversation_turn_id: null, turn_index: 0,
    follow_up_resolved: false, resolved_query: "q", answer: "ok", mode: "deep_research", evidence: [] });
  await withToken(page);
  await page.goto("/ask");
  await expect(page.getByLabel("Use data tables")).not.toBeChecked();
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Profile and CHAT" }).click();
  await dialog.locator("#setting-chat\\.use_structured_data").selectOption("true");
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  await expect(dialog.getByText("Saved.")).toBeVisible();
  await dialog.getByRole("button", { name: "Close" }).click();
  await expect(page.getByLabel("Use data tables")).toBeChecked();
  await page.getByRole("textbox").first().fill("What is in the tables?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect.poll(() => m.calls.find((c) => c.path.endsWith("/turns"))?.body).toMatchObject({ use_structured_data: true });
});

test("the header says CHAT only once INGESTION is stopped", async ({ page }) => {
  await page.clock.install();
  const m = await mock(page);
  await withToken(page);
  await page.goto("/ask");
  await expect(page.getByText("this computer")).toBeVisible();
  m.ingestion = false;
  await page.clock.runFor(20_000);
  await expect(page.getByText("CHAT only")).toBeVisible();
  await expect(page.getByRole("link", { name: "INGESTION" })).toHaveCount(0);
});

test("big Settings sections start closed and say how many values differ from the defaults", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /settings"] = () => ({
    note: "n",
    settings: ["a", "b", "c"].map((k, i) => setting(`models.task.${k}`, "Models per task", { group: "ingestion", kind: "choice",
      options: ["x", "y"], default: "x", value: i === 0 ? "y" : null, changed: i === 0 })),
  });
  await withToken(page);
  await page.goto("/ingest");
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Ingestion" }).click();
  await expect(dialog.getByLabel("Models per task: changed")).toHaveText("1 changed from the default");
  await expect(dialog.locator("#setting-models\\.task\\.a")).toBeHidden();
  await dialog.getByText("Models per task").first().click();
  await expect(dialog.locator("#setting-models\\.task\\.a")).toBeVisible();
});

test("a step limit is picked from the list of steps", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /settings"] = () => ({
    note: "n",
    settings: [setting("ingestion.stage_limits_usd", "Budget", { group: "ingestion", kind: "limits", default: {},
      options: ["expand-ontology", "extract-entities"] })],
  });
  await withToken(page);
  await page.goto("/ingest");
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Ingestion" }).click();
  await dialog.getByLabel("Add a step to ingestion.stage_limits_usd").selectOption("test: extract-entities");
  await expect(dialog.locator("#setting-ingestion\\.stage_limits_usd")).toHaveValue("test: extract-entities=");
});

test("each review says which review it is", async ({ page }) => {
  await runPage(page, { ...RUN, problem: { kind: "review", stage: "review-merged-ontology", message: "Look at the classes." } });
  const gate = page.getByRole("region", { name: "Waiting for you" });
  await expect(gate.getByRole("heading", { name: "Merged ontology: before expansion, so no new classes yet" })).toBeVisible();
});

test("the expanded ontology review is named as the one with the new classes", async ({ page }) => {
  await runPage(page, RUN);
  await expect(page.getByRole("heading", { name: "Expanded ontology: the new classes from your documents" })).toBeVisible();
});

test("the test set list says which JSON files were skipped and why", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /testsets"] = () => ({ root: "/data/documents", testsets: [],
    skipped: [{ path: "notes.json", reason: "not a test set: no questions list" }] });
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByText("1 JSON file was not listed: see why").click();
  await expect(page.getByText("not a test set: no questions list")).toBeVisible();
});

// --- M8: where the graph is used, and publishing it to a server -------------------------

test("GUIDED step 11 asks where the graph will be used", async ({ page }) => {
  const m = await mock(page);
  m.ingest["POST /plan"] = (_r, _u, body) => {
    const b = body as Record<string, unknown>;
    if (!b.where) {
      return { questions: [{ key: "where", flag: "--where", options: ["local", "server"],
        text: "Where will this graph be used?\n  local   this computer only\n  server  this computer and a server" }] };
    }
    return { plan: { files_count: 3 }, stages: ["x"], estimate_lines: [], saved_limit: null,
      decisions: [{ choice: "where", value: "this computer and a server", source: "this run", why: "chosen by the user" }] };
  };
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByRole("radio", { name: "GUIDED" }).click();
  await page.getByRole("button", { name: "Make the plan" }).click();
  const questions = page.getByRole("region", { name: "Questions" });
  await questions.getByLabel("Where will this graph be used?").selectOption("server");
  await page.getByRole("button", { name: /Make the plan/ }).click();
  const plan = page.getByRole("region", { name: "Plan" });
  await expect(plan.getByText("Where the graph will be used")).toBeVisible();
  expect(m.calls.filter((c) => c.path === "/plan").at(-1)!.body).toMatchObject({ where: "server" });
});

test("a finished run is published only after its checks and the user's yes", async ({ page }) => {
  const m = await mock(page);
  const done = { ...RUN, status: "completed", problem: null, plan: {}, stages: [] };
  m.ingest["GET /runs/{id}"] = () => done;
  m.ingest["GET /server"] = () => ({ configured: true, documents: 4, previous: false, publishing: false });
  const sent: Record<string, unknown>[] = [];
  m.ingest["POST /runs/{id}/publish"] = (_r, _u, body) => {
    const b = body as Record<string, unknown>;
    sent.push(b);
    if (b.dry_run) {
      return { text: "Publish to the server: what would be sent\n  From: this computer's graph (13 graph tables, 9.1 MB)\n"
        + "  1. A backup of the server's whole graphrag schema is saved to /backups ... personal data.\n\nAll checks passed.",
        refusals: [], started: false, ocre_classes: 0 };
    }
    return { text: "", refusals: [], started: true };
  };
  await withToken(page);
  await page.goto(`/ingest/runs/${RUN.id}`);
  const panel = page.getByRole("region", { name: "Publish to a server" });
  await expect(panel.getByText("The server now has 4 documents in its graph")).toBeVisible();
  await expect(panel.getByRole("button", { name: "Publish to the server" })).toHaveCount(0); // checks first
  await panel.getByRole("button", { name: "Check what would be sent" }).click();
  await expect(panel.getByLabel("What would be sent")).toContainText("personal data");
  page.once("dialog", (d) => d.accept());
  await panel.getByRole("button", { name: "Publish to the server" }).click();
  await expect(panel.getByText(/Publishing: its steps appear/)).toBeVisible();
  expect(sent.map((b) => b.dry_run)).toEqual([true, false]);
  expect(JSON.stringify(m.calls)).not.toMatch(/postgres(ql)?:\/\//); // the address never reaches the browser
});

test("a refused check offers no Publish button, and no server says how to set one", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /runs/{id}"] = () => ({ ...RUN, status: "completed", problem: null, plan: {}, stages: [] });
  m.ingest["GET /server"] = () => ({ configured: true, documents: 4, previous: true, publishing: false });
  m.ingest["POST /runs/{id}/publish"] = () => ({ text: "Refused, nothing will be written to the server:\n  - two copies do not fit",
    refusals: ["two copies do not fit"], started: false, ocre_classes: 0 });
  await withToken(page);
  await page.goto(`/ingest/runs/${RUN.id}`);
  const panel = page.getByRole("region", { name: "Publish to a server" });
  await expect(panel.getByRole("button", { name: "Roll back the server" })).toBeVisible();
  await panel.getByRole("button", { name: "Check what would be sent" }).click();
  await expect(panel.getByLabel("What would be sent")).toContainText("two copies do not fit");
  await expect(panel.getByRole("button", { name: "Publish to the server" })).toHaveCount(0);
  m.ingest["GET /server"] = () => ({ configured: false });
  await page.reload();
  await expect(panel.getByText("YEGI_SERVER_DATABASE_URL")).toBeVisible();
});

test("Settings -> Server says what to do, and prepares the server only after a confirm", async ({ page }) => {
  const m = await mock(page);
  await withToken(page);
  await page.goto("/ingest");
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Ingestion" }).click();
  const panel = dialog.getByRole("region", { name: "Server" });
  await expect(panel.getByText("No server address")).toBeVisible();
  await expect(panel.getByText(/Connect \(top of the page\) -> Session pooler \(port 5432\)/)).toBeVisible();
  await expect(panel.getByRole("button", { name: "Prepare the server" })).toHaveCount(0);

  m.ingest["GET /server/check"] = () => ({ state: "not_migrated", checked_at: "2026-12-28T00:01:00Z",
    fix: "The server has no YEGI tables yet. Press Prepare the server.", extensions: { vector: "extensions", pg_trgm: "extensions" } });
  let prepared = 0;
  m.ingest["POST /server/prepare"] = (_r, _u, body) => {
    prepared += 1;
    expect(body).toEqual({ confirmed: true });
    return { state: "ok", checked_at: "2026-12-28T00:02:00Z", fix: "Ready.", documents: 0, output: "The server is ready." };
  };
  await panel.getByRole("button", { name: "Check again" }).click();
  await expect(panel.getByText("Not prepared yet")).toBeVisible();
  await expect(panel.getByText("vector in schema extensions, pg_trgm in schema extensions")).toBeVisible();
  page.once("dialog", (d) => d.dismiss());
  await panel.getByRole("button", { name: "Prepare the server" }).click();
  expect(prepared).toBe(0); // no confirm, nothing done
  page.once("dialog", (d) => d.accept());
  await panel.getByRole("button", { name: "Prepare the server" }).click();
  await expect(panel.getByLabel("Server status").getByText("OK")).toBeVisible();
  await expect(panel.getByLabel("Prepare output")).toHaveText("The server is ready.");
  expect(prepared).toBe(1);
  expect(JSON.stringify(m.calls)).not.toMatch(/postgres(ql)?:\/\//);
});

test("GUIDED offers the prebuilt Finance ontology, says what it was built on, and recommends using it as it is", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /prebuilt"] = () => [{
    id: "finance", title: "Prebuilt Finance ontology", summary: "Financial statements and the entities that report them.",
    approved: true, classes_added: 300, problem: null,
    licences: ["FIBO: MIT", "YEGI additions: CC BY 4.0"],
    licence_statement: "YEGI Finance Ontology (c) 2026 Veerla Venkata Ram Rao. YEGI's additions and core ontologies are licensed under CC BY 4.0: you may share and adapt them, including commercially, with attribution to \"Veerla Venkata Ram Rao, YEGI Finance Ontology\", a link to the licence, and an indication of changes. Includes FIBO (c) EDM Council, Inc. and OMG Commons (c) Object Management Group, both under the MIT licence; their notices are in THIRD_PARTY_NOTICES. Built from public SEC EDGAR filings; contains no text from them.",
    built_on: { base: ["FIBO 2026Q1", "OMG Commons"], corpora: { sources: ["EDGAR", "HKEX"], filing_types: ["10-K", "annual report"],
      companies: 20, filings: 24, years: ["2024", "2025"] }, checks: ["SEC company facts"], method: "merge + expand-only",
      models: ["gpt-6.1-terra"], yegi_version: "0.9", date: "2026-12-30" },
  }];
  m.ingest["POST /plan"] = () => ({ plan: { files_count: 3 }, stages: ["merge"], decisions: [], estimate_lines: [],
    warnings: [], readiness: [], not_used: [] });
  await withToken(page);
  await page.goto("/ingest/new");
  await page.getByRole("radio", { name: "GUIDED" }).click();
  await page.getByText("The prebuilt Finance ontology").click();
  await expect(page.getByText(/Classes added from 24 documents of 20 companies/)).toBeVisible();
  await expect(page.getByText(/YEGI Finance Ontology \(c\) 2026 Veerla Venkata Ram Rao.*Built from public SEC EDGAR filings; contains no text from them/)).toBeVisible();
  await expect(page.getByText(/Recommended: use it as it is/)).toBeVisible();
  const how = page.getByLabel("What happens to the ontology");
  await expect(how.locator("option")).toHaveText(["(ask me)", "use it as it is (recommended)", "expand-only with my documents"]);
  await how.selectOption("keep");
  await expect(page.getByLabel("Documents new classes come from")).toHaveCount(0); // nothing to choose: no new classes
  await page.getByRole("button", { name: "reports" }).first().click();
  await page.getByRole("button", { name: "Make the plan" }).click();
  await expect.poll(() => m.calls.some((c) => c.path === "/plan")).toBe(true);
  const sent = m.calls.find((c) => c.path === "/plan")!.body as Record<string, unknown>;
  expect(sent).toMatchObject({ ontology: "prebuilt", prebuilt: "finance", mode: "guided", ontology_mode: "keep" });

  // CHOOSE FOR ME uses it as it is, whatever was answered in GUIDED before.
  await how.selectOption("expand-only");
  await page.getByRole("radio", { name: "CHOOSE FOR ME" }).click();
  await expect(page.getByText(/no ontology is built and there is no ontology cost/)).toBeVisible();
  await page.getByRole("button", { name: "Make the plan" }).click();
  await expect.poll(() => m.calls.filter((c) => c.path === "/plan").length).toBe(2);
  const again = m.calls.filter((c) => c.path === "/plan")[1].body as Record<string, unknown>;
  expect(again).toMatchObject({ ontology: "prebuilt", mode: "choose-for-me", ontology_mode: null });
});

test("a prebuilt ontology's review shows all that is needed to approve it", async ({ page }) => {
  const m = await runPage(page, { ...RUN, problem: { kind: "review", stage: "review-prebuilt", message: "Check the classes." } });
  m.ingest["GET /runs/{id}/review"] = () => ({
    kind: "prebuilt", title: "Prebuilt Finance ontology", duplicates: "# Duplicate handling",
    kept: [
      { iri: "x:a", label: "AuditFirm", other_names: ["AccountingFirm"], parent: "Organization", why: "proposed from 2 companies' filings",
        description: "A firm that examines accounts.", companies: ["Tesla", "BYD"] },
      { iri: "x:b", label: "LeaseTerm", other_names: [], parent: "Duration", why: "x", description: "How long a lease runs.", companies: ["BHP", "Enel"] },
    ],
    dropped: [{ iri: "x:c", label: "Battery", why: "not a finance or business concept", companies: ["CATL", "BYD"] }],
    links: [{ a: "debt", a_iri: "f:debt", relation: "equivalent", b: "Debt", b_iri: "y:Debt" }],
  });
  await page.reload();
  const review = page.getByRole("region", { name: "Prebuilt ontology review" });
  await expect(review.getByText("2 classes kept, 1 dropped")).toBeVisible();
  const kept = review.getByRole("table", { name: "Kept classes" });
  for (const text of ["AuditFirm", "AccountingFirm", "Organization", "A firm that examines accounts."])
    await expect(kept.getByRole("cell", { name: text, exact: true })).toBeVisible();
  await review.getByText(/^Dropped \(1/).click();
  await expect(review.getByRole("cell", { name: "not a finance or business concept" })).toBeVisible();
  await review.getByLabel("Find in both lists").fill("lease");
  await expect(kept.getByRole("cell", { name: "AuditFirm", exact: true })).toHaveCount(0);
  await expect(review.getByRole("button", { name: /additions.owl \(optional/ })).toBeVisible();
  await page.getByRole("button", { name: "Approve", exact: true }).click();
  await expect.poll(() => m.calls.some((c) => c.path.endsWith("/approve"))).toBe(true);
});
