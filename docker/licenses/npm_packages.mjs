// Lists the npm packages bundled into the web app (the production
// dependencies of package.json and theirs), with license, source and license
// text, as JSON for third_party_notices.py. Run in the UI build stage:
//   node npm_packages.mjs [folder with package.json] > npm-packages.json
import fs from "node:fs";
import path from "node:path";

const root = path.resolve(process.argv[2] || ".");
const seen = new Map();

function find(name, from) {
  for (let dir = from; ; dir = path.dirname(dir)) {
    const p = path.join(dir, "node_modules", name, "package.json");
    if (fs.existsSync(p)) return p;
    if (path.dirname(dir) === dir) throw new Error(`${name} is not installed (from ${from})`);
  }
}

function licenseText(dir) {
  const file = fs.readdirSync(dir).find((f) => /^(licen[cs]e|copying)(\.|$)/i.test(f));
  return file ? fs.readFileSync(path.join(dir, file), "utf8") : "";
}

function walk(name, from) {
  const file = find(name, from);
  const pkg = JSON.parse(fs.readFileSync(file, "utf8"));
  const key = `${pkg.name}@${pkg.version}`;
  if (seen.has(key)) return;
  const repo = typeof pkg.repository === "string" ? pkg.repository : pkg.repository?.url;
  const license = typeof pkg.license === "string" ? pkg.license
    : (pkg.licenses || []).map((l) => l.type || l).join(" OR ");
  seen.set(key, { name: pkg.name, version: pkg.version, license, source: repo || pkg.homepage || "",
                  text: licenseText(path.dirname(file)) });
  for (const dep of Object.keys(pkg.dependencies || {})) walk(dep, path.dirname(file));
}

const top = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
for (const dep of Object.keys(top.dependencies || {})) walk(dep, root);
process.stdout.write(JSON.stringify([...seen.values()].sort((a, b) => a.name.localeCompare(b.name)), null, 1));
