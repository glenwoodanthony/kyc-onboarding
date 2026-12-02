/* Service worker: cache the app shell and OpenCV.js so repeat visits load
 * instantly and the 10 MB OpenCV download happens once.
 *
 * Only files under /capture/ are cached; API calls (/applications/...) are outside
 * this worker's scope and always go to the network. Bump VERSION when a file
 * changes, so phones drop the old copies.
 */
const VERSION = "capture-v1";
const SHELL = [
  "./",
  "index.html",
  "styles.css",
  "app.js",
  "quality.js",
  "manifest.webmanifest",
  "icon.svg",
];

self.addEventListener("install", function (event) {
  event.waitUntil(
    caches.open(VERSION).then(function (cache) { return cache.addAll(SHELL); })
  );
  self.skipWaiting();
});

self.addEventListener("activate", function (event) {
  event.waitUntil(
    caches.keys().then(function (keys) {
      return Promise.all(keys.filter(function (k) { return k !== VERSION; }).map(function (k) {
        return caches.delete(k);
      }));
    }).then(function () { return self.clients.claim(); })
  );
});

self.addEventListener("fetch", function (event) {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || !url.pathname.startsWith("/capture/")) return;

  if (url.pathname.endsWith("/vendor/opencv.js")) {
    // Large and pinned: cache-first, stored on first use.
    event.respondWith(
      caches.open(VERSION).then(function (cache) {
        return cache.match(request).then(function (hit) {
          return hit || fetch(request).then(function (response) {
            if (response.ok) cache.put(request, response.clone());
            return response;
          });
        });
      })
    );
    return;
  }

  // App shell: network first so updates show up, cache when offline or slow to fail.
  event.respondWith(
    fetch(request).then(function (response) {
      if (response.ok) {
        const copy = response.clone();
        caches.open(VERSION).then(function (cache) { cache.put(request, copy); });
      }
      return response;
    }).catch(function () {
      return caches.match(request).then(function (hit) {
        return hit || caches.match("index.html");
      });
    })
  );
});
