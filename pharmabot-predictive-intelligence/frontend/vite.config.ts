import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `--mode demo` builds a static site that replays a recording instead of calling the API.
export default defineConfig(({ mode }) => ({
  plugins: [react()],
  assetsInclude: ["**/*.glb"],
  base: mode === "demo" ? "./" : "/",
  server: {
    fs: { allow: [".."] },
    proxy: { "/api": process.env.API_URL ?? "http://localhost:8080" },
  },
  build: {
    outDir: mode === "demo" ? "dist-demo" : "dist",
    chunkSizeWarningLimit: 900,
    assetsInlineLimit: 0,
  },
}));
