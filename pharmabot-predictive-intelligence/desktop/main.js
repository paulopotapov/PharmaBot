// Opens at once with a recorded session, starts the real platform in Docker behind it, and
// switches to live data when it answers.
const { app, BrowserWindow, Menu, clipboard, ipcMain, net, protocol, shell } = require("electron");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { Platform } = require("./platform");

const RESOURCES = app.isPackaged ? process.resourcesPath : path.join(__dirname, "stage");
const DEMO = path.join(RESOURCES, "demo");
const START = "pharmabot://demo/index.html";

protocol.registerSchemesAsPrivileged([
  { scheme: "pharmabot", privileges: { standard: true, secure: true, supportFetchAPI: true } },
]);
if (!app.requestSingleInstanceLock()) app.quit();

let win;
let platform;
let status = { text: "", actions: [] };

const isLive = (url) => platform.origin && url.startsWith(`${platform.origin}/`);

function show(text, actions = []) {
  status = { text, actions };
  win?.webContents.send("status", status);
}

async function start() {
  try {
    await platform.start(show);
    show("");
    win?.loadURL(`${platform.origin}/${new URL(win.webContents.getURL()).hash}`);
    // training is not needed to look around, and its image is by far the largest
    platform.startTraining().catch((e) => platform.log(`training unavailable: ${e.message}`));
  } catch (e) {
    platform.log(e.stack);
    show(`${e.message} Showing a recorded session.`, e.actions ?? ["retry", "log"]);
  }
}

const ACTIONS = {
  retry: start,
  log: () => shell.openPath(platform.logFile),
  docker: () => shell.openExternal("https://www.docker.com/products/docker-desktop/"),
};

function open() {
  win = new BrowserWindow({
    width: 1440, height: 900, minWidth: 420, minHeight: 560,
    title: app.name, backgroundColor: "#f1f2f3",
    webPreferences: { preload: path.join(__dirname, "preload.js") },
  });
  win.on("closed", () => { win = null; });
  win.webContents.on("did-finish-load", () => win.webContents.send("status", status));
  // everything else, such as MLflow, belongs in the browser
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:/.test(url)) shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e) => {
    if (!isLive(e.url) && !e.url.startsWith("pharmabot://demo/")) e.preventDefault();
  });
  win.loadURL(platform.running ? `${platform.origin}/` : START);
}

function menu() {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { role: "appMenu" }, { role: "editMenu" },
    { label: "Platform", submenu: [
      { label: "Copy operator password", click: () => clipboard.writeText(platform.password()) },
      { label: "Open log", click: ACTIONS.log },
    ] },
    { role: "viewMenu" }, { role: "windowMenu" },
  ]));
}

app.whenReady().then(() => {
  platform = new Platform(path.join(RESOURCES, "platform"), app.getPath("userData"), app.getVersion());
  protocol.handle("pharmabot", (request) => {
    const file = path.normalize(path.join(DEMO, decodeURIComponent(new URL(request.url).pathname)));
    if (!file.startsWith(DEMO + path.sep)) return new Response("", { status: 404 });
    return net.fetch(pathToFileURL(file).toString());
  });
  // The person at this computer is the operator, so the platform's own page is signed in.
  ipcMain.on("token", (e) => { e.returnValue = isLive(e.senderFrame.url) ? platform.token : null; });
  ipcMain.on("action", (_, name) => { if (Object.hasOwn(ACTIONS, name)) ACTIONS[name](); });
  menu();
  open();
  start();
});
app.on("second-instance", () => { win ? (win.restore(), win.focus()) : open(); });
app.on("activate", () => { if (!win && platform) open(); });
app.on("window-all-closed", () => { if (process.platform !== "darwin") app.quit(); });
app.on("will-quit", () => platform?.stop());
