// After changing style.css, app.js, worker.js or manifest.js: raise v=3 everywhere (index.html, app.js, worker.js, here) and SHELL below.
// Lets the page open without internet. The model is stored separately by worker.js, in the "urdu-model" cache.
const SHELL = "shell-v3";
const FILES = ["./", "style.css?v=3", "app.js?v=3", "worker.js?v=3", "assets/manifest.js?v=3", "assets/sample.wav", "vendor/ort.wasm.min.js", "vendor/ort-wasm-simd-threaded.mjs",
  "fonts/nastaliq.woff2", "fonts/geist.woff2", "unityalgo-logo.png"];
self.addEventListener("install", (e) => { self.skipWaiting(); e.waitUntil(caches.open(SHELL).then((c) => c.addAll(FILES.map((f) => new Request(f, { cache: "reload" }))))); });
self.addEventListener("activate", (e) => e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k.startsWith("shell-") && k !== SHELL).map((k) => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener("fetch", (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin || u.pathname.endsWith(".bin")) return;
  e.respondWith((async () => {                       // newest page when online, saved page when offline
    const c = await caches.open(SHELL);
    try { const r = await fetch(e.request); if (r.status === 200) c.put(e.request, r.clone()); return r; }
    catch { return (await c.match(e.request)) || (e.request.mode === "navigate" && await c.match("./")) || Response.error(); }
  })());
});
