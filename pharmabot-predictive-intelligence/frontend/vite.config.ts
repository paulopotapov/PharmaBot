import { readFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

/** Puts scripts, styles, fonts, the robot and the recording into one HTML file. */
function singleFile(): Plugin {
  return {
    name: "single-file",
    enforce: "post",
    generateBundle: { order: "post", handler(_, bundle) {
      const page = bundle["index.html"];
      if (page?.type !== "asset") throw new Error("index.html is missing");
      let html = String(page.source);
      const recording = gzipSync(readFileSync("public/recording.json"), { level: 9 }).toString("base64");
      for (const [name, file] of Object.entries(bundle)) {
        if (name === "index.html") continue;
        const tag = file.type === "chunk"
          ? new RegExp(`<script[^>]*src="[^"]*${file.fileName}"[^>]*></script>`)
          : new RegExp(`<link[^>]*href="[^"]*${file.fileName}"[^>]*>`);
        if (tag.test(html)) {
          const text = file.type === "chunk"
            // a module runs after the page is parsed, and "</script" would end it early
            ? `<script type="module">${file.code.replaceAll("</script", "<\\/script")}</script>`
            : `<style>${file.source}</style>`;
          html = html.replace(tag, () => text);
        }
        delete bundle[name];
      }
      page.source = html.replace("</body>", () =>
        `<script type="application/gzip" id="recording">${recording}</script></body>`);
    } },
  };
}

// `--mode demo` builds a static site that replays a recording instead of calling the API.
// With SINGLE_FILE=1 the same demo becomes one HTML file that opens without a server.
export default defineConfig(({ mode }) => {
  const demo = mode === "demo";
  const single = demo && process.env.SINGLE_FILE === "1";
  return {
    plugins: [react(), single && singleFile()],
    assetsInclude: ["**/*.glb"],
    base: demo ? "./" : "/",
    // the recording belongs to the demo only
    publicDir: demo && !single ? "public" : false,
    server: {
      fs: { allow: [".."] },
      proxy: { "/api": process.env.API_URL ?? "http://localhost:8080" },
    },
    build: {
      outDir: single ? "dist-single" : demo ? "dist-demo" : "dist",
      chunkSizeWarningLimit: single ? 5000 : 900,
      assetsInlineLimit: single ? Infinity : 0,
      modulePreload: !single,
      rollupOptions: single ? { output: { codeSplitting: false } } : {},
    },
  };
});
