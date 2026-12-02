/* Photo quality checks with OpenCV.js: blur and glare.
 *
 * OpenCV.js is about 10 MB, so it's loaded after the page is up (Quality.load) and
 * cached by the service worker; the app works without it. check() resolves to
 *   {ok: true, ...scores}                     looks fine
 *   {ok: false, problem: "blur"|"glare", ...} ask for a retake
 *   {skipped: true}                           OpenCV not ready in time; upload anyway
 *
 * Thresholds were tuned at phone width on the synthetic documents. Sharp ones score
 * 1300-3700 on the blur check, the degraded and creased permits (which OCR still
 * reads) about 30, and 4px-blurred copies 0-2. A white glare spot drawn on a card is
 * caught (2-5% of the frame), but on white paper it merges with the page, which is
 * excluded as background, so glare on bills and letters goes unnoticed. Both
 * checks are deliberately lenient: "Upload anyway" is always offered, and OCR runs
 * regardless.
 */
(function () {
  "use strict";

  const OPENCV_URL = "vendor/opencv.js";
  const WORK_WIDTH = 1000;          // analyse at this width; enough detail, fast on phones
  const BLUR_MIN_VARIANCE = 20;     // Laplacian variance below this reads as blurry
  const GLARE_LEVEL = 250;          // grey level treated as blown-out highlight
  const GLARE_MIN_AREA = 0.015;     // a highlight blob covering >= 1.5% of the frame...
  const GLARE_MAX_AREA = 0.35;      // ...but not the white page/background itself

  let ready = null;

  function load() {
    if (ready) return ready;
    ready = new Promise(function (resolve, reject) {
      const script = document.createElement("script");
      script.src = OPENCV_URL;
      script.async = true;
      script.onerror = function () { reject(new Error("OpenCV.js failed to load")); };
      script.onload = function () {
        const cv = window.cv;
        if (!cv) return reject(new Error("OpenCV.js loaded without cv"));
        // Builds differ: cv may be a ready module, a module still compiling its
        // WebAssembly, or a promise of one. Results are boxed ({cv}) because some
        // builds give the module a then(), and resolving with it would loop.
        if (cv.Mat) {
          resolve({ cv: cv });
        } else if (cv instanceof Promise) {
          cv.then(function (mod) { window.cv = mod; resolve({ cv: mod }); }, reject);
        } else {
          cv.onRuntimeInitialized = function () { resolve({ cv: window.cv }); };
        }
      };
      document.head.appendChild(script);
    });
    ready.catch(function () { ready = null; }); // allow another try later
    return ready;
  }

  function timeout(ms) {
    return new Promise(function (resolve) { setTimeout(resolve, ms, null); });
  }

  /* source: a canvas, image or video frame already drawn to a canvas. */
  async function check(source, waitMs) {
    const box = await Promise.race([load().catch(function () { return null; }), timeout(waitMs || 5000)]);
    if (!box) return { skipped: true };
    const cv = box.cv;

    const scale = Math.min(1, WORK_WIDTH / source.width);
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(source.width * scale);
    canvas.height = Math.round(source.height * scale);
    canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);

    const mats = [];
    function keep(m) { mats.push(m); return m; }
    try {
      const rgba = keep(cv.imread(canvas));
      const grey = keep(new cv.Mat());
      cv.cvtColor(rgba, grey, cv.COLOR_RGBA2GRAY);

      // Blur: a sharp document has strong edges, so a high Laplacian variance.
      const lap = keep(new cv.Mat());
      cv.Laplacian(grey, lap, cv.CV_64F);
      const mean = keep(new cv.Mat());
      const std = keep(new cv.Mat());
      cv.meanStdDev(lap, mean, std);
      const sharpness = Math.pow(std.doubleAt(0, 0), 2);

      // Glare: a blown-out blob of a size a highlight has. Opening removes specks.
      const bright = keep(new cv.Mat());
      cv.threshold(grey, bright, GLARE_LEVEL, 255, cv.THRESH_BINARY);
      const kernel = keep(cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(7, 7)));
      cv.morphologyEx(bright, bright, cv.MORPH_OPEN, kernel);
      const labels = keep(new cv.Mat());
      const stats = keep(new cv.Mat());
      const centroids = keep(new cv.Mat());
      const n = cv.connectedComponentsWithStats(bright, labels, stats, centroids, 8, cv.CV_32S);
      const total = canvas.width * canvas.height;
      let glare = 0;
      for (let i = 1; i < n; i++) {           // label 0 is the dark background
        const share = stats.intAt(i, cv.CC_STAT_AREA) / total;
        if (share <= GLARE_MAX_AREA && share > glare) glare = share;
      }

      const scores = { sharpness: Math.round(sharpness), glare: Math.round(glare * 1000) / 1000 };
      if (sharpness < BLUR_MIN_VARIANCE) return Object.assign({ ok: false, problem: "blur" }, scores);
      if (glare >= GLARE_MIN_AREA) return Object.assign({ ok: false, problem: "glare" }, scores);
      return Object.assign({ ok: true }, scores);
    } finally {
      mats.forEach(function (m) { m.delete(); });
    }
  }

  window.Quality = { load: load, check: check };
})();
