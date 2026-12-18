// Render one p5.js 2.x + p5.brush sketch to a PNG in headless chromium (SwiftShader WebGL).
//
// Ported from Modal's paint_flowers renderer (helpers RENDER_JS): the page, the seeded
// Math.random, the 700x700 viewport and the toDataURL polling are the published ones; the
// package and browser paths come from the environment, and every network request the
// page makes is refused.
//
// usage: node render.js <sketch.js>
// env:   PAINT_RENDER_MODULES   node_modules holding p5, p5.brush and puppeteer-core
//        PAINT_RENDER_CHROMIUM  chromium executable
//        PAINT_RENDER_WATCHDOG_MS  kill the browser and exit 3 after this long (under the caller's timeout)
// stdout "PNGB64:<base64>" on success; stderr "SKETCH_ERROR: ..." (exit 2) when the sketch
// leaves no canvas, "RENDER_ERROR: ..." (exit 3) when the browser fails.

const fs = require('fs');
const path = require('path');

const modules = process.env.PAINT_RENDER_MODULES;
const puppeteer = require(path.join(modules, 'puppeteer-core'));

function readFirst(candidates) {
  for (const p of candidates) {
    if (fs.existsSync(p)) return fs.readFileSync(p, 'utf8');
  }
  throw new Error('missing ' + candidates[0]);
}

(async () => {
  const sketch = fs.readFileSync(process.argv[2], 'utf8');
  const p5js = readFirst([
    path.join(modules, 'p5/lib/p5.min.js'),
    path.join(modules, 'p5/dist/p5.min.js'),
  ]);
  const brushjs = fs.readFileSync(path.join(modules, 'p5.brush/dist/p5.brush.js'), 'utf8');
  const buildHtml = (src) => `<!DOCTYPE html><html><head><meta charset="utf-8">
<script>
(function () {
  let s = 1;
  Math.random = function () {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
})();
</script>
<script>${p5js}</script>
<script>${brushjs}</script>
<style>html,body{margin:0}</style>
</head><body>
<script>window.__err=null;window.__setupDone=false;window.onerror=(m)=>{window.__err=String(m)};window.onunhandledrejection=(e)=>{window.__err=String(e.reason)};</script>
<script>try{(0,eval)(${JSON.stringify(src).replace(/</g, '\\u003c')} + ";if(typeof setup==='function')window.setup=setup;if(typeof draw==='function')window.draw=draw")}catch(e){window.__err=String(e)}</script>
<script>
if (typeof window.setup === "function") {
  const original = window.setup;
  window.setup = function () {
    try { return original.apply(this, arguments); }
    finally { window.__setupDone = true; }
  };
} else {
  window.__setupDone = true;
}
</script>
</body></html>`;
  // chromium runs detached from node: keep its profile in the work dir, and kill it ourselves
  // if the sketch never finishes, before the caller's timeout kills node.
  const browser = await puppeteer.launch({
    executablePath: process.env.PAINT_RENDER_CHROMIUM,
    headless: 'new',
    userDataDir: path.join(process.cwd(), 'chromium-profile'),
    handleSIGTERM: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu',
           '--use-gl=angle', '--use-angle=swiftshader',
           '--enable-unsafe-swiftshader', '--disable-gpu-sandbox'],
  });
  const watchdogMs = Number(process.env.PAINT_RENDER_WATCHDOG_MS || 0);
  if (watchdogMs > 0) {
    setTimeout(() => {
      console.error('RENDER_ERROR: watchdog after ' + watchdogMs + ' ms');
      try { browser.process().kill('SIGKILL'); } catch (e) {}
      process.exit(3);
    }, watchdogMs).unref();
  }
  const attempt = async (src) => {
    const page = await browser.newPage();
    // No network for the sketch: the page is inline, so any request it makes is refused.
    await page.setRequestInterception(true);
    page.on('request', (req) => {
      const url = req.url();
      if (url.startsWith('data:') || url === 'about:blank') req.continue();
      else req.abort();
    });
    await page.setViewport({ width: 700, height: 700 });
    try {
      await page.setContent(buildHtml(src), { waitUntil: 'load', timeout: 20000 });
      await page.waitForFunction(
        'window.__err !== null || (window.__setupDone && document.querySelector("canvas"))',
        { timeout: 15000 }).catch(() => {});
      let dataUrl = null;
      let prev = '';
      for (let i = 0; i < 12; i++) {
        await new Promise(r => setTimeout(r, 1000));
        dataUrl = await page.evaluate(
          "document.querySelector('canvas') ? document.querySelector('canvas').toDataURL('image/png') : null"
        );
        if (!dataUrl) break;
        if (dataUrl === prev) break;
        prev = dataUrl;
      }
      const err = await page.evaluate('window.__err');
      if (!dataUrl) return { err: err || 'no canvas', buf: null };
      const buf = Buffer.from(dataUrl.split(',')[1], 'base64');
      return { err, buf };
    } finally {
      await page.close();
    }
  };

  try {
    const res = await attempt(sketch);
    if (!res.buf) {
      console.error('SKETCH_ERROR: ' + (res.err || 'no canvas'));
      process.exit(2);
    }
    // A pipe takes about 64 KB at once: exit only once stdout has taken the whole line.
    await new Promise((resolve, reject) => process.stdout.write(
      'PNGB64:' + Buffer.from(res.buf).toString('base64'), (e) => (e ? reject(e) : resolve())));
    process.exit(0);
  } finally {
    await browser.close();
  }
})().catch(e => { console.error('RENDER_ERROR: ' + e); process.exit(3); });
