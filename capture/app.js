/* Capture app: start an application, photograph documents, upload, show status.
 *
 * Talks to the API on the same origin (api/main.py). The application id is kept in
 * localStorage so a reload, or a dropped connection, picks up where it left off.
 */
(function () {
  "use strict";

  const STORE_KEY = "kyc.applicationId";
  const MAX_SIDE = 2000;      // longest side of the uploaded photo, in pixels
  const JPEG_QUALITY = 0.85;  // about 300-600 KB for a document photo
  const POLL_MIN_MS = 5000;
  const POLL_MAX_MS = 15000;

  const DOCUMENT_TYPES = [
    ["national_id", "National ID card", "🪪"],
    ["passport", "Passport", "🛂"],
    ["drivers_permit", "Driver's permit", "🚗"],
    ["birth_certificate", "Birth certificate", "📜"],
    ["utility_bill", "Utility bill", "💡"],
    ["payslip", "Payslip", "💼"],
    ["address_letter", "Proof-of-address letter", "✉️"],
  ];
  const LABELS = Object.fromEntries(DOCUMENT_TYPES.map(function (t) { return [t[0], t[1]]; }));

  const $ = function (id) { return document.getElementById(id); };

  const state = {
    appId: localStorage.getItem(STORE_KEY),
    docType: null,
    stream: null,
    photo: null,        // {blob, url}
    pollTimer: null,
    pollDelay: POLL_MIN_MS,
  };

  // --- screens -------------------------------------------------------------

  function show(name) {
    document.querySelectorAll(".screen").forEach(function (s) {
      s.hidden = s.id !== "screen-" + name;
    });
    if (name !== "camera") stopCamera();
    if (name === "camera") startCamera();
    if (name === "status") refreshStatus(true);
    else stopPolling();
    const heading = document.querySelector("#screen-" + name + " h2");
    if (heading) { heading.tabIndex = -1; heading.focus({ preventScroll: true }); }
    window.scrollTo(0, 0);
  }

  document.addEventListener("click", function (event) {
    const target = event.target.closest("[data-go]");
    if (target) show(target.dataset.go);
  });

  // --- API -----------------------------------------------------------------

  async function api(method, path, body) {
    const response = await fetch(path, {
      method: method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
    if (!response.ok) {
      const error = new Error("HTTP " + response.status);
      error.status = response.status;
      throw error;
    }
    return response.json();
  }

  function forgetApplication() {
    state.appId = null;
    localStorage.removeItem(STORE_KEY);
  }

  // --- 1. start --------------------------------------------------------------

  $("start-form").addEventListener("submit", async function (event) {
    event.preventDefault();
    const country = $("country").value.trim();
    const error = $("start-error");
    if (!country) {
      error.textContent = "Please enter a country.";
      error.hidden = false;
      $("country").focus();
      return;
    }
    error.hidden = true;
    const button = event.submitter || this.querySelector("button");
    button.disabled = true;
    button.textContent = "Starting…";
    try {
      const app = await api("POST", "/applications", { country: country });
      state.appId = app.id;
      localStorage.setItem(STORE_KEY, app.id);
      show("type");
    } catch (e) {
      error.textContent = navigator.onLine
        ? "Something went wrong. Please try again."
        : "You're offline. Connect and try again.";
      error.hidden = false;
    } finally {
      button.disabled = false;
      button.textContent = "Start";
    }
  });

  // --- 2. document type -----------------------------------------------------

  DOCUMENT_TYPES.forEach(function (t) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn secondary";
    button.dataset.type = t[0];
    const icon = document.createElement("span");
    icon.className = "icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = t[2];
    button.append(icon, document.createTextNode(t[1]));
    button.addEventListener("click", function () {
      state.docType = t[0];
      $("camera-title").textContent = t[1];
      show("camera");
    });
    $("type-list").appendChild(button);
  });

  // --- 3. camera -------------------------------------------------------------

  async function startCamera() {
    const error = $("camera-error");
    error.hidden = true;
    $("shoot").disabled = true;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      error.textContent = "This browser can't open the camera here. Choose a photo instead.";
      error.hidden = false;
      return;
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
      });
      if ($("screen-camera").hidden) return stopCamera(); // left while waiting
      const video = $("video");
      video.srcObject = state.stream;
      await video.play().catch(function () {});
      $("shoot").disabled = false;
    } catch (e) {
      error.textContent = e && e.name === "NotAllowedError"
        ? "Camera access was blocked. Allow it in your browser settings, or choose a photo instead."
        : "We couldn't open the camera. Choose a photo instead.";
      error.hidden = false;
    }
  }

  function stopCamera() {
    if (state.stream) {
      state.stream.getTracks().forEach(function (track) { track.stop(); });
      state.stream = null;
    }
    $("video").srcObject = null;
  }

  /* Copy the region (sx, sy, sw, sh) of source to a canvas, longest side <= MAX_SIDE. */
  function scaledCanvas(source, sx, sy, sw, sh) {
    const scale = Math.min(1, MAX_SIDE / Math.max(sw, sh));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(sw * scale);
    canvas.height = Math.round(sh * scale);
    canvas.getContext("2d").drawImage(source, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  $("shoot").addEventListener("click", function () {
    const video = $("video");
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw) return;
    // The preview is cropped to fill its box (object-fit: cover); capture the same
    // region, so the photo is exactly what the applicant framed.
    const box = video.getBoundingClientRect();
    const boxRatio = box.width / box.height;
    let sw = vw;
    let sh = vh;
    if (vw / vh > boxRatio) sw = vh * boxRatio;
    else sh = vw / boxRatio;
    usePhoto(scaledCanvas(video, (vw - sw) / 2, (vh - sh) / 2, sw, sh));
  });

  $("file").addEventListener("change", async function () {
    const file = this.files && this.files[0];
    this.value = "";
    if (!file) return;
    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      usePhoto(scaledCanvas(bitmap, 0, 0, bitmap.width, bitmap.height));
      bitmap.close();
    } catch (e) {
      $("camera-error").textContent = "That file isn't a photo we can read. Try another.";
      $("camera-error").hidden = false;
    }
  });

  // --- 4. check -------------------------------------------------------------

  const MESSAGES = {
    blur: "Too blurry. Hold your phone steady, tap the screen to focus, and try again.",
    glare: "Glare spotted. Tilt the document away from the light, or turn off the flash.",
  };

  async function usePhoto(canvas) {
    const blob = await new Promise(function (resolve) {
      canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY);
    });
    if (state.photo) URL.revokeObjectURL(state.photo.url);
    state.photo = { blob: blob, url: URL.createObjectURL(blob) };
    $("preview").src = state.photo.url;

    const result = $("check-result");
    result.className = "notice";
    result.textContent = "Checking photo quality…";
    $("use").textContent = "Upload this photo";
    $("use").className = "btn primary";
    show("check");

    const verdict = await window.Quality.check(canvas).catch(function () { return { skipped: true }; });
    result.dataset.sharpness = verdict.sharpness;
    result.dataset.glare = verdict.glare;
    if (verdict.skipped) {
      result.className = "notice";
      result.textContent = "We couldn't check this photo here, but you can still upload it. Make sure all the text is sharp and readable.";
    } else if (verdict.ok) {
      result.className = "notice ok";
      result.textContent = "Looks good! All the text should be readable.";
    } else {
      result.className = "notice warn";
      result.textContent = MESSAGES[verdict.problem];
      $("use").textContent = "Upload anyway";
      $("use").className = "btn link";
    }
  }

  $("retake").addEventListener("click", function () { show("camera"); });
  $("use").addEventListener("click", function () { upload(); });

  // --- 5. upload -------------------------------------------------------------

  function send(blob) {
    return new Promise(function (resolve, reject) {
      const form = new FormData();
      form.append("document_type", state.docType);
      form.append("file", blob, "photo.jpg");
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/applications/" + state.appId + "/documents");
      xhr.timeout = 120000;
      xhr.upload.onprogress = function (e) {
        if (!e.lengthComputable) return;
        const percent = Math.round((e.loaded / e.total) * 100);
        $("progress").value = percent;
        $("upload-msg").textContent = "Uploading… " + percent + "%";
      };
      xhr.onload = function () {
        if (xhr.status >= 200 && xhr.status < 300) return resolve();
        const error = new Error("HTTP " + xhr.status);
        error.status = xhr.status;
        reject(error);
      };
      xhr.onerror = xhr.ontimeout = function () { reject(new Error("network")); };
      xhr.send(form);
    });
  }

  async function upload() {
    show("upload");
    $("progress").value = 0;
    $("upload-msg").textContent = "Starting upload…";
    $("upload-error").hidden = true;
    $("upload-retry").hidden = true;
    $("upload-back").hidden = true;
    for (let attempt = 1; ; attempt++) {
      try {
        await send(state.photo.blob);
        $("upload-msg").textContent = "Uploaded.";
        show("status");
        return;
      } catch (e) {
        if (!e.status && attempt < 2) {
          // A dropped connection on mobile is common; try once more on our own.
          $("upload-msg").textContent = "Connection dropped. Retrying…";
          await new Promise(function (r) { setTimeout(r, 2000); });
          continue;
        }
        let message = "The upload didn't finish. Check your connection and try again.";
        if (e.status === 404) {
          forgetApplication();
          message = "This application has expired. Please start a new one.";
        } else if (e.status === 413) {
          message = "That photo is too large. Retake it and try again.";
        } else if (e.status === 415) {
          message = "That file isn't a photo we can read. Retake it and try again.";
        } else if (e.status) {
          message = "Something went wrong on our side. Please try again.";
        }
        $("upload-msg").textContent = "";
        $("upload-error").textContent = message;
        $("upload-error").hidden = false;
        if (e.status === 404) {
          $("upload-retry").textContent = "Start again";
          $("upload-retry").onclick = function () { show("start"); };
        } else {
          $("upload-retry").textContent = "Try again";
          $("upload-retry").onclick = upload;
          $("upload-back").hidden = false;
        }
        $("upload-retry").hidden = false;
        return;
      }
    }
  }

  // --- 6. status -------------------------------------------------------------

  function describe(doc) {
    if (doc.status === "processing") return ["processing", "Reading…", "This can take a minute or two."];
    if (doc.status === "failed") return ["failed", "Problem", doc.error || "Please upload it again."];
    const codes = ((doc.extraction && doc.extraction.document.flags) || []).map(function (f) { return f.code; });
    if (codes.includes("EXTRACTION_FAILED")) return ["failed", "Unreadable", "We couldn't read it. Try a clearer photo."];
    if (codes.includes("DOCUMENT_TYPE_MISMATCH")) return ["review", "Check", "This doesn't look like a " + LABELS[doc.document_type].toLowerCase() + "."];
    if (codes.includes("DOCUMENT_EXPIRED")) return ["review", "Expired", "This document has expired."];
    if (codes.length) return ["review", "Received", "Our team will review it."];
    return ["done", "Done", "Read successfully."];
  }

  function render(app) {
    const list = $("doc-list");
    list.replaceChildren();
    app.documents.forEach(function (doc) {
      const d = describe(doc);
      const item = document.createElement("li");
      item.dataset.status = d[0];
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = LABELS[doc.document_type] || doc.document_type;
      const detail = document.createElement("span");
      detail.className = "detail";
      detail.textContent = d[2];
      name.appendChild(detail);
      const pill = document.createElement("span");
      pill.className = "pill " + d[0];
      pill.textContent = d[1];
      item.append(name, pill);
      list.appendChild(item);
    });
    if (!app.documents.length) {
      const empty = document.createElement("li");
      empty.textContent = "No documents yet.";
      list.appendChild(empty);
    }
    const busy = app.documents.some(function (d) { return d.status === "processing"; });
    $("status-note").hidden = !busy;
    const mismatch = (app.packet_flags || []).some(function (f) {
      return f.code === "NAME_MISMATCH" || f.code === "DOB_MISMATCH";
    });
    $("packet-note").hidden = !mismatch;
    $("packet-note").textContent = mismatch
      ? "The details on your documents don't all match. If your name has changed, our team may ask for proof such as a marriage certificate."
      : "";
    $("type-to-status").hidden = !app.documents.length;
    return busy;
  }

  function stopPolling() {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }

  async function refreshStatus(reset) {
    stopPolling();
    if (reset) state.pollDelay = POLL_MIN_MS;
    if (!state.appId) return show("start");
    let busy = true;
    try {
      busy = render(await api("GET", "/applications/" + state.appId));
    } catch (e) {
      if (e.status === 404) {
        forgetApplication();
        return show("start");
      }
      // Offline or server busy: keep the last list and try again later.
    }
    if (busy && !$("screen-status").hidden) {
      state.pollTimer = setTimeout(refreshStatus, state.pollDelay);
      state.pollDelay = Math.min(POLL_MAX_MS, state.pollDelay * 1.5);
    }
  }

  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "visible" && !$("screen-status").hidden) refreshStatus(true);
  });

  $("start-over").addEventListener("click", function () {
    forgetApplication();
    $("country").value = "";
    show("start");
  });

  // --- connection and start-up ----------------------------------------------

  function updateNet() { $("net").hidden = navigator.onLine; }
  window.addEventListener("online", updateNet);
  window.addEventListener("offline", updateNet);
  updateNet();

  async function resume() {
    if (!state.appId) return show("start");
    try {
      const app = await api("GET", "/applications/" + state.appId);
      show(app.documents.length ? "status" : "type");
    } catch (e) {
      if (e.status === 404) forgetApplication();
      show(state.appId ? "type" : "start");
    }
  }
  resume();

  window.addEventListener("load", function () {
    // The 10 MB OpenCV.js comes after everything else, so it never delays the app.
    window.Quality.load().catch(function () {});
    if ("serviceWorker" in navigator && window.isSecureContext) {
      navigator.serviceWorker.register("sw.js").catch(function () {});
    }
  });
})();
