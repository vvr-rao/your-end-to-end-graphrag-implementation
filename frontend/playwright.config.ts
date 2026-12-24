import { defineConfig, devices } from "@playwright/test";

// Two sets:
//   mocked  the UI against invented answers (every screen, gate and error);
//   live    the real CHAT and INGESTION services with fake provider keys
//           (E2E_LIVE=1; CI starts them): no key may reach the browser.
// The UI is the production build, served by `vite preview`.
export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL: "http://localhost:4173", trace: "retain-on-failure" },
  projects: [
    { name: "mocked", testMatch: /mocked\.spec\.ts/, use: { ...devices["Desktop Chrome"] } },
    { name: "live", testMatch: /live\.spec\.ts/, use: { ...devices["Desktop Chrome"] } },
  ],
  webServer: {
    command: "npx vite preview --port 4173 --strictPort",
    url: "http://localhost:4173",
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
