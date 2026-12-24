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
        return json(route, { status: "ok", service: base === INGEST ? "ingestion" : "chat" });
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
        setting("concurrency.summarization", "Concurrency", { group: "ingestion", default: 64, max: 512 }),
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

test("documents can be removed; the file itself is not touched", async ({ page }) => {
  const m = await mock(page);
  m.ingest["GET /documents"] = () => ({
    documents: [{ iri: "doc:1", title: "Annual report", status: "ACTIVE", version: 1, created_at: "2026-12-24T00:00:00Z", chunks: 12 }],
    not_read: [{ path: "scan.pdf", status: "unreadable", reason: "no text layer" }],
    last_run: "r1",
    run_unfinished: null,
  });
  m.ingest["DELETE /documents/{iri}"] = () => ({ output: "ok" });
  await withToken(page);
  await page.goto("/ingest/documents");
  await expect(page.getByText("scan.pdf — unreadable: no text layer")).toBeVisible();
  page.once("dialog", (d) => {
    expect(d.message()).toContain("The file itself is not touched.");
    d.accept();
  });
  await page.getByRole("button", { name: "Remove" }).click();
  expect(m.calls.find((c) => c.method === "DELETE")?.path).toBe("/documents/doc%3A1");
});
