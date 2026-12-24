// Builds "PharmaBot Predictive Intelligence.app" in out/, with the recorded demo and the
// platform's sources inside. Works on macOS and Linux; Linux needs rcodesign to sign.
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const { productName } = require("./package.json");

const ROOT = path.join(__dirname, "..");
const STAGE = path.join(__dirname, "stage");
const OUT = path.join(__dirname, "out");
// what the container images are built from, and nothing private or generated
const PLATFORM = [".dockerignore", "README.md", "pyproject.toml", "backend", "cad-models", "data-pipeline", "digital-twin", "frontend",
  "infrastructure", "machine-learning", "mlops", "robot-adapters", "telemetry-simulator"];
const SKIP = /(^|\/)(node_modules|dist|dist-demo|dist-single|__pycache__|\.venv|\.env|secrets\.env|recording\.json|[^/]+\.egg-info)$|^machine-learning\/build$|^infrastructure\/(k8s|k8s-observability|gcp)$/;

const run = (cmd, args, cwd = __dirname) => execFileSync(cmd, args, { cwd, stdio: "inherit" });

function stage() {
  fs.rmSync(STAGE, { recursive: true, force: true });
  if (!fs.existsSync(path.join(ROOT, "frontend/node_modules"))) run("npm", ["ci"], path.join(ROOT, "frontend"));
  run("npm", ["run", "build:demo"], path.join(ROOT, "frontend"));
  fs.cpSync(path.join(ROOT, "frontend/dist-demo"), path.join(STAGE, "demo"), { recursive: true });
  for (const name of PLATFORM) {
    fs.cpSync(path.join(ROOT, name), path.join(STAGE, "platform", name), {
      recursive: true, filter: (from) => !SKIP.test(path.relative(ROOT, from)),
    });
  }
}

async function main() {
  stage();
  if (process.argv.includes("--stage-only")) return;
  fs.rmSync(OUT, { recursive: true, force: true });
  const { packager } = await import("@electron/packager");
  const arch = process.argv.find((a) => a.startsWith("--arch="))?.slice(7) ?? "arm64";
  const [dir] = await packager({
    dir: __dirname, out: OUT, platform: "darwin", arch, icon: path.join(__dirname, "icon.icns"),
    appBundleId: "pt.medrobots.pharmabot-predictive-intelligence",
    appCategoryType: "public.app-category.developer-tools",
    extraResource: [path.join(STAGE, "demo"), path.join(STAGE, "platform")],
    ignore: [/^\/(stage|out|build\.js|icon\.(png|icns)|package-lock\.json)/],
  });
  const bundle = path.join(dir, `${productName}.app`);
  // Without an Apple developer account the signature is ad hoc: macOS runs it, but asks once.
  if (process.platform === "darwin") run("codesign", ["--force", "--deep", "--sign", "-", bundle]);
  else run("rcodesign", ["sign", bundle]);
  const zip = path.join(OUT, `${productName.replaceAll(" ", "-")}-mac-${arch}.zip`);
  run("zip", ["-qry", zip, path.basename(bundle)], dir);
  console.log(zip);
}

main().catch((e) => { console.error(e); process.exit(1); });
