// Runs the platform's own Docker Compose project from a private copy in the user's data folder.
const { spawn } = require("node:child_process");
const { randomBytes } = require("node:crypto");
const fs = require("node:fs");
const net = require("node:net");
const path = require("node:path");

// Version 2 stores different data. A project of its own leaves the old data untouched.
const PROJECT = "pharmabot-app-v2";
const CORE = ["frontend", "api", "ingest", "inference", "simulator"];
const TRAINING = ["mlflow", "trainer"];
// apps opened from the Dock get a bare PATH, without Docker or its credential helper
const PATH = [
  process.env.PATH, "/usr/local/bin", "/opt/homebrew/bin",
  "/Applications/Docker.app/Contents/Resources/bin",
  path.join(process.env.HOME ?? "", ".docker/bin"),
].join(path.delimiter);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Containers run as other users, so a copy that only its owner can read does not start. */
function makeReadable(source, copy) {
  const stat = fs.statSync(source);
  const extra = stat.isDirectory() || stat.mode & 0o100 ? 0o555 : 0o444;
  fs.chmodSync(copy, stat.mode | extra);
  if (stat.isDirectory()) {
    for (const name of fs.readdirSync(source)) makeReadable(path.join(source, name), path.join(copy, name));
  }
}

const problem = (message, actions) => Object.assign(new Error(message), { actions });

function portFree(port) {
  return new Promise((resolve) => {
    const s = net.createServer().once("error", () => resolve(false));
    s.listen(port, "127.0.0.1", () => s.close(() => resolve(true)));
  });
}

class Platform {
  constructor(source, dataDir, version) {
    this.source = source;
    this.dir = path.join(dataDir, "platform");
    this.version = version;
    this.logFile = path.join(dataDir, "platform.log");
    fs.mkdirSync(dataDir, { recursive: true });
    fs.writeFileSync(this.logFile, "");
    this.running = false;
    this.token = null;
    this.origin = null;
  }

  log(text) { fs.appendFileSync(this.logFile, `${text}\n`); }

  docker(args, onLine) {
    return new Promise((resolve, reject) => {
      const p = spawn("docker", args, { env: { ...process.env, PATH } });
      let out = "";
      let last = "";
      const read = (data) => {
        this.log(data.toString().trimEnd());
        for (const line of data.toString().split("\n")) {
          if (line.trim()) last = line.trim();
          onLine?.(line);
        }
      };
      p.stdout.on("data", (d) => { out += d; read(d); });
      p.stderr.on("data", read);
      p.on("error", reject);
      p.on("close", (code) => code === 0 ? resolve(out.trim()) : reject(Object.assign(new Error(`docker ${args.join(" ")} ended with ${code}`), { last })));
    });
  }

  compose(args, onLine) {
    const infra = path.join(this.dir, "infrastructure");
    return this.docker(["compose", "-p", PROJECT, "--project-directory", infra, "-f", path.join(infra, "compose.yaml"), ...args], onLine);
  }

  async ensureDocker(show) {
    const ready = () => this.docker(["info", "--format", "{{.ServerVersion}}"]).then(() => true);
    try {
      return await ready();
    } catch (e) {
      if (e.code === "ENOENT") throw problem("The live platform needs Docker Desktop.", ["docker", "retry"]);
    }
    show("Starting Docker");
    if (process.platform === "darwin") spawn("open", ["-g", "-a", "Docker"]);
    for (let i = 0; i < 60; i++) {
      await sleep(3000);
      if (await ready().catch(() => false)) return true;
    }
    throw problem("Docker did not start.");
  }

  /** Copies a new version of the platform, and keeps the passwords and ports of the old one. */
  install() {
    const stamp = path.join(this.dir, ".version");
    if (!fs.existsSync(stamp) || fs.readFileSync(stamp, "utf8") !== this.version) {
      const kept = this.readEnv();
      fs.rmSync(this.dir, { recursive: true, force: true });
      fs.cpSync(this.source, this.dir, { recursive: true });
      this.writeEnv(kept);
      makeReadable(this.source, this.dir);
      fs.writeFileSync(stamp, this.version);
    }
  }

  get envFile() { return path.join(this.dir, "infrastructure", ".env"); }

  readEnv() {
    if (!fs.existsSync(this.envFile)) return {};
    return Object.fromEntries(fs.readFileSync(this.envFile, "utf8").split("\n").filter(Boolean)
      .map((l) => [l.slice(0, l.indexOf("=")), l.slice(l.indexOf("=") + 1)]));
  }

  writeEnv(env) {
    fs.writeFileSync(this.envFile, Object.entries(env).map(([k, v]) => `${k}=${v}\n`).join(""), { mode: 0o600 });
  }

  password() { return this.readEnv().OPERATOR_PASSWORD ?? ""; }

  async configure() {
    const env = this.readEnv();
    for (const key of ["POSTGRES_PASSWORD", "MQTT_ROBOT_PASSWORD", "MQTT_PLATFORM_PASSWORD", "SESSION_SECRET"]) {
      env[key] ??= randomBytes(16).toString("hex");
    }
    env.OPERATOR_PASSWORD ??= randomBytes(6).toString("hex");
    if (!(await this.compose(["ps", "-q", "--status", "running", "frontend"]).catch(() => ""))) {
      let port = Number(env.WEB_PORT ?? 18080);
      while (!(await portFree(port))) port += 1;
      env.WEB_PORT = port;
      port = Math.max(Number(env.MLFLOW_PORT ?? 0), port + 1);
      while (!(await portFree(port))) port += 1;
      env.MLFLOW_PORT = port;
    }
    this.writeEnv(env);
    this.origin = `http://localhost:${env.WEB_PORT}`;
  }

  /** Builds the images once per version. */
  async build(services, show) {
    const stamp = path.join(this.dir, `.built-${services[0]}`);
    if (fs.existsSync(stamp) && fs.readFileSync(stamp, "utf8") === this.version) return;
    await this.compose(["--progress", "plain", "build", ...services], (line) => {
      const step = line.match(/\[(\S+)(?: \S+)? +(\d+)\/(\d+)\]/);
      if (step) show?.(`Preparing the live platform, only this first time: ${step[1]}, step ${step[2]} of ${step[3]}`);
    });
    fs.writeFileSync(stamp, this.version);
  }

  async start(show) {
    show("Starting the live platform");
    await this.ensureDocker(show);
    this.install();
    try {
      await this.configure();
      await this.build(["api", "frontend"], show);
      show("Starting the live platform");
      await this.compose(["up", "-d", "--no-build", "--wait", "--wait-timeout", "240", ...CORE]);
      await this.signIn();
    } catch (e) {
      this.log(e.message);
      await this.compose(["logs", "--tail", "30"]).catch(() => {});
      throw problem(`The live platform could not start${e.last ? ` (${e.last.slice(0, 160)})` : ""}.`);
    }
    this.running = true;
  }

  async signIn() {
    for (let i = 0; ; i++) {
      try {
        const r = await fetch(`${this.origin}/api/session`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ password: this.password() }),
        });
        if (!r.ok) throw new Error(`sign-in answered ${r.status}`);
        this.token = (await r.json()).token;
        return;
      } catch (e) {
        if (i === 20) throw e;
        await sleep(1000);
      }
    }
  }

  async startTraining() {
    await this.build(TRAINING);
    await this.compose(["up", "-d", "--no-build", ...TRAINING]);
  }

  /** Stops the containers without holding up the app. Data and trained models are kept. */
  stop() {
    if (!this.origin) return;
    const infra = path.join(this.dir, "infrastructure");
    spawn("docker", ["compose", "-p", PROJECT, "--project-directory", infra, "-f", path.join(infra, "compose.yaml"), "stop"],
      { env: { ...process.env, PATH }, detached: true, stdio: "ignore" }).unref();
  }
}

module.exports = { Platform };
