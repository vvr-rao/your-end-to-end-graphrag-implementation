// The UI against the real CHAT and INGESTION services, started with FAKE
// provider keys (CI: .github/workflows/ci.yml, job ui). Walks every page and
// chooses the preset, checks the keys against a fake OpenAI (its free model list)
// and asks for a plan (nothing paid), then searches the
// pages, browser storage, console, every request and reply, and the servers'
// logs for the keys. None may appear anywhere.
import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

const LIVE = process.env.E2E_LIVE === "1";
const TOKEN = process.env.E2E_TOKEN ?? "";
const KEYS = (process.env.E2E_FAKE_KEYS ?? "").split(",").filter(Boolean);
const LOGS = (process.env.E2E_LOGS ?? "").split(",").filter(Boolean);

test.skip(!LIVE, "set E2E_LIVE=1 with the services running (CI does)");

test("no provider key reaches the browser, the network or the logs", async ({ page }) => {
  test.setTimeout(300_000);
  expect(KEYS.length).toBeGreaterThan(0);
  const seen: string[] = [];
  page.on("console", (m) => seen.push(`console: ${m.text()}`));
  page.on("request", (r) => seen.push(`request: ${r.url()} ${JSON.stringify(r.headers())} ${r.postData() ?? ""}`));
  page.on("response", async (r) => {
    try {
      seen.push(`response: ${r.url()} ${JSON.stringify(r.headers())} ${await r.text()}`);
    } catch {
      /* a redirect or an aborted body */
    }
  });
  await page.addInitScript((t) => localStorage.setItem("graphrag.bearer", t), TOKEN);

  await page.goto("/ask");
  await expect(page.getByRole("link", { name: "INGESTION" })).toBeVisible();
  // First visit: the model preset is chosen before anything else (OpenAI only is selected).
  const chooser = page.getByRole("dialog", { name: "Choose a model preset" });
  await expect(chooser).toBeVisible({ timeout: 30_000 });
  seen.push(`page: ${await page.content()}`);
  await chooser.getByRole("button", { name: "Use this preset" }).click();
  // It stays open with each key's result (the fake OpenAI offers every model).
  await expect(chooser.getByLabel("Key openai")).toContainText("openai: OK", { timeout: 60_000 });
  seen.push(`page: ${await page.content()}`);
  await chooser.getByRole("button", { name: "Done" }).click();
  await expect(chooser).toHaveCount(0);
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Connection" }).click();
  await dialog.getByRole("button", { name: "Save and check" }).click();
  await expect(dialog.getByText("CHAT: token accepted (this computer).")).toBeVisible();
  await expect(dialog.getByText("INGESTION: token accepted.")).toBeVisible();
  seen.push(`page: ${await page.content()}`);
  await dialog.getByRole("button", { name: "Profile and CHAT" }).click();
  await expect(dialog.getByText("Anyone with the shared token can change these settings.")).toBeVisible();
  await dialog.getByRole("textbox", { name: "Your name" }).fill(`E2E ${Date.now()}`);
  await dialog.getByRole("button", { name: "Save", exact: true }).click();
  await expect(dialog.getByText("Saved.")).toBeVisible();
  await dialog.getByRole("button", { name: "Ingestion" }).click();
  const keys = dialog.getByRole("region", { name: "Model preset and keys" });
  await expect(keys.getByLabel("Key openai")).toContainText("openai: OK", { timeout: 30_000 });
  seen.push(`page: ${await page.content()}`);
  await dialog.getByRole("button", { name: "Close" }).click();

  await page.goto("/ingest/new");
  await page.getByRole("button", { name: "e2e" }).first().click();
  await page.getByRole("button", { name: "Make the plan" }).click();
  await expect(page.getByRole("region", { name: "Plan" }).getByText(/files to read/)).toBeVisible({ timeout: 120_000 });
  seen.push(`page: ${await page.content()}`);
  for (const [path, heading] of [["/ingest", "Runs"], ["/ingest/documents", "Documents"], ["/conversations", null]] as const) {
    await page.goto(path);
    if (heading) await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
    await page.waitForTimeout(2000); // let the first answers arrive
    seen.push(`page ${path}: ${await page.content()}`);
  }
  seen.push(`storage: ${await page.evaluate(() => JSON.stringify({ ...localStorage }) + JSON.stringify({ ...sessionStorage }))}`);
  seen.push(`cookies: ${JSON.stringify(await page.context().cookies())}`);
  for (const log of LOGS) seen.push(`log ${log}: ${readFileSync(log, "utf-8")}`);

  const all = seen.join("\n");
  for (const key of KEYS) {
    const at = all.indexOf(key);
    expect(at, `a key was found: ...${all.slice(Math.max(0, at - 200), at)}`).toBe(-1);
  }
  // The names may be shown (which keys are set); never the values.
  expect(all).toContain("OPENAI_API_KEY");
});

test("a wrong token is refused with CORS headers by both services", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("graphrag.bearer", "not-the-token"));
  await page.goto("/ask");
  await page.getByRole("button", { name: /Settings/ }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Connection" }).click();
  await dialog.getByRole("button", { name: "Save and check" }).click();
  // Both services are asked in turn; a busy runner needs more than the default 5 s.
  await expect(dialog.getByText("CHAT: The token was refused. Check it in Settings.")).toBeVisible({ timeout: 30_000 });
  await expect(dialog.getByText("INGESTION: The token was refused. Check it in Settings.")).toBeVisible();
});
