// Render one p5.js + p5.brush sketch in headless chromium (SwiftShader WebGL).
//
// usage: node render.js <sketch.js> <seed>
// env:   PAINT_RENDER_CHROMIUM  chromium executable (required; the Python side resolves it)
//        PAINT_RENDER_MODULES   node_modules folder holding p5, p5.brush and puppeteer-core
// stdout: one line "PNGB64:<base64 png>" on success.
// exit:  0 ok, 2 SKETCH_ERROR (the sketch threw), 3 RENDER_ERROR (browser or canvas failure).
//
// DRAFT (call 1): TODO(published) check the LCG, poll cadence and launch flags against
// helpers/__init__.py.

"use strict";

const fs = require("fs");
const path = require("path");

const SKETCH_ERROR = 2;
const RENDER_ERROR = 3;
const VIEWPORT = 700;
const POLL_MS = 1000;
const POLL_TRIES = 12;

const modules = process.env.PAINT_RENDER_MODULES;
const puppeteer = require(path.join(modules, "puppeteer-core"));

function libraryPath(pkg, candidates) {
  for (const rel of candidates) {
    const full = path.join(modules, pkg, rel);
    if (fs.existsSync(full)) return full;
  }
  throw new Error(`cannot find the browser build of ${pkg}`);
}

function page_html(sketch, seed) {
  const p5 = fs.readFileSync(libraryPath("p5", ["lib/p5.min.js", "lib/p5.js"]), "utf8");
  const brush = fs.readFileSync(
    libraryPath("p5.brush", ["dist/p5.brush.js", "dist/brush.js", "p5.brush.js"]),
    "utf8",
  );
  // Seeded Math.random (32-bit LCG) installed before any library runs.
  const seeded = `(() => { let s = ${seed >>> 0};
    Math.random = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return s / 4294967296; };
  })();`;
  const esc = (code) => code.replace(/<\/script/gi, "<\\/script");
  return `<!doctype html><html><head><meta charset="utf-8">
<style>html,body{margin:0;padding:0;background:#fff}</style>
<script>${seeded}</script>
<script>window.__sketchErrors = []; window.addEventListener("error", e => window.__sketchErrors.push(String(e.message)));</script>
<script>${esc(p5)}</script>
<script>${esc(brush)}</script>
</head><body><script>${esc(sketch)}</script></body></html>`;
}

async function main() {
  const [sketchPath, seedArg] = process.argv.slice(2);
  const sketch = fs.readFileSync(sketchPath, "utf8");
  const seed = Number.parseInt(seedArg || "0", 10);
  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: process.env.PAINT_RENDER_CHROMIUM,
      headless: true,
      args: [
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--ignore-gpu-blocklist",
      ],
    });
  } catch (err) {
    process.stderr.write(`RENDER_ERROR: launch: ${err.message}\n`);
    process.exit(RENDER_ERROR);
  }
  let code = 0;
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: VIEWPORT, height: VIEWPORT, deviceScaleFactor: 1 });
    // No network for the sketch: every request is refused; the page is inline.
    await page.setRequestInterception(true);
    page.on("request", (req) => (req.url().startsWith("data:") ? req.continue() : req.abort()));
    await page.setContent(page_html(sketch, seed), { waitUntil: "load" });

    let previous = null;
    let png = null;
    for (let i = 0; i < POLL_TRIES; i++) {
      await new Promise((r) => setTimeout(r, POLL_MS));
      const state = await page.evaluate(() => {
        const canvas = document.querySelector("canvas");
        return { errors: window.__sketchErrors, url: canvas ? canvas.toDataURL("image/png") : null };
      });
      if (state.errors.length) {
        process.stderr.write(`SKETCH_ERROR: ${state.errors[0]}\n`);
        code = SKETCH_ERROR;
        break;
      }
      if (state.url && state.url === previous) {
        png = state.url;
        break;
      }
      previous = state.url;
    }
    if (code === 0) {
      if (!png) {
        process.stderr.write("RENDER_ERROR: canvas did not settle\n");
        code = RENDER_ERROR;
      } else {
        process.stdout.write(`PNGB64:${png.slice(png.indexOf(",") + 1)}\n`);
      }
    }
  } catch (err) {
    process.stderr.write(`RENDER_ERROR: ${err.message}\n`);
    code = RENDER_ERROR;
  } finally {
    await browser.close().catch(() => {});
  }
  process.exit(code);
}

main();
