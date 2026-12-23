import "@fontsource-variable/geist";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { httpSource } from "./data/http";
import "./styles.css";

const root = createRoot(document.getElementById("root")!);
const source = import.meta.env.MODE === "demo"
  ? import("./data/demo").then((m) => m.demoSource("./recording.json"))
  : Promise.resolve(httpSource);
source.then(
  (s) => root.render(<StrictMode><App source={s} /></StrictMode>),
  () => root.render(<p className="boot">The recording could not be loaded. Reload to try again.</p>),
);
