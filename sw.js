const CACHE_NAME = "vbi-shell-v10";
const APP_FILES = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./icon.svg",
  "./pwa-icons/icon-192.png",
  "./pwa-icons/icon-512.png",
  "./scripts/market_allocation.js",
  "./styles/launch_screen.css",
  "./scripts/launch_screen.js",
  "./assets/vitangi-hero.svg"
];

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => cache.addAll(APP_FILES))
  );
  self.skipWaiting();
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(key => key !== CACHE_NAME).map(key => caches.delete(key)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", event => {
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;

  // Refresh data from the provider first; retain the last successful copy offline.
  const isAppData = /\/data\/[^/]+\.json$/.test(url.pathname);
  if (isAppData) {
    event.respondWith(
      fetch(event.request, { cache: "no-store" }).then(response => {
        if (response.ok) {
          const copy = response.clone();
          event.waitUntil(
            caches.open(CACHE_NAME).then(cache => cache.put(event.request, copy))
          );
        }
        return response;
      }).catch(async () => {
        const cached = await caches.match(event.request);
        if (cached) {
          const headers = new Headers(cached.headers);
          headers.set("X-VBI-Data-Source", "cache-fallback");
          return new Response(cached.body, {
            status: cached.status,
            statusText: cached.statusText,
            headers
          });
        }
        return new Response(JSON.stringify({
          error: "OFFLINE",
          message: "No saved data is available. Reconnect to refresh VITANGI."
        }), {
          status: 503,
          headers: { "Content-Type": "application/json; charset=utf-8" }
        });
      })
    );
    return;
  }

  // Cache the app shell and newly requested same-origin assets for offline launch.
  event.respondWith(
    caches.match(event.request).then(cached =>
      cached || fetch(event.request).then(response => {
        if (response.ok) {
          const copy = response.clone();
          event.waitUntil(
            caches.open(CACHE_NAME).then(cache => cache.put(event.request, copy))
          );
        }
        return response;
      }).catch(() => caches.match("./index.html"))
    )
  );
});
