# PPI-1950 verification

Base: main `00735b752eb3b0d20a62e02ae22865453b1a3de4`.

- `npm ci`, `npm run typecheck`, `npm test` (11 tests, 2 files), `npm run build`, `npm run build:demo`: passed.
- Browser: Chromium, original standalone build (`frontend/dist-single/index.html`), recorded simulation, 1920 × 1080 CSS viewport at device scale factor 2.
- Checks: eight visible fleet markers, fleet/single switch, working CAD canvas, open digital twin, pointer drag/orbit, wheel zoom, reset camera, shell transparency, exploded slider, component callout selection, maintenance navigation and AI model table. No uncaught page errors observed. Additional Chromium check selected PB-04 through the custom combobox, verified that the selected unit carried into Digital Twin, and confirmed zero native select elements.
- No native HTML select in frontend source; existing custom ARIA combobox reused.
- Evidence: [five browser screenshots](portfolio-case-study.md).
- No backend or recorded dataset changes. Live backend, physical robots, Safari/macOS and end-to-end retraining were not tested. Bundler reports a large JS chunk warning.
- Logo is cropped from the supplied MedROBOTS reference; a vector original would improve brand asset resolution.
- Integrated into the existing [Engineering Portfolio](https://paulo-potapov-portfolio.nurturingvole2048.chatgpt.site), version 2, deployment succeeded. The existing homepage cover is the fleet screenshot; the PharmaBot detail opens the five original 4K screenshots with English and Portuguese editorial captions, full-resolution links and simulated-data qualification. The other project entries and existing audience are preserved. Portfolio JavaScript syntax, file references and DOM navigation/translation checks passed; the Sites preview relay was unavailable, so browser visual QA of the portfolio itself was not completed. No second application is created.
