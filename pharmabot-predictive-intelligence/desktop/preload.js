const { ipcRenderer } = require("electron");

const token = ipcRenderer.sendSync("token");
if (token) sessionStorage.setItem("pharmabot-session", token);

const LABEL = { retry: "Try again", log: "Open log", docker: "Get Docker Desktop" };

/** A strip under the page that says what the live platform is doing. */
ipcRenderer.on("status", (_, { text, actions }) => {
  let bar = document.getElementById("app-status");
  if (!text) { bar?.remove(); document.body.style.paddingBottom = ""; return; }
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "app-status";
    bar.setAttribute("role", "status");
    bar.style.cssText = "position:fixed;left:0;right:0;bottom:0;min-height:44px;padding:5px 20px;display:flex;"
      + "align-items:center;gap:12px;background:#19c3ea;color:#101315;font-weight:560;z-index:99";
    document.body.append(bar);
    document.body.style.paddingBottom = "44px";
  }
  const label = document.createElement("span");
  label.textContent = text;
  label.style.marginRight = "auto";
  bar.replaceChildren(label, ...actions.map((name) => {
    const b = document.createElement("button");
    b.textContent = LABEL[name];
    b.style.minHeight = "32px";
    b.addEventListener("click", () => ipcRenderer.send("action", name));
    return b;
  }));
});
