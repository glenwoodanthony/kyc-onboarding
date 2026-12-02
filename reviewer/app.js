/* Reviewer dashboard: sign in, work through the queue, decide on applications.
 *
 * All data comes from /staff/* (api/reviewer.py), which needs the session cookie.
 * Extracted text comes from customer documents, so everything is rendered with
 * textContent, never innerHTML.
 */
(function () {
  "use strict";

  const DOC_LABELS = {
    national_id: "National ID card",
    passport: "Passport",
    drivers_permit: "Driver's permit",
    birth_certificate: "Birth certificate",
    utility_bill: "Utility bill",
    payslip: "Payslip",
    address_letter: "Proof-of-address letter",
  };

  // [short label for chips, severity, what it means for a reviewer]
  const FLAGS = {
    PROMPT_INJECTION_SUSPECTED: ["Injection suspected", "bad",
      "Some lines read like instructions to the AI and were withheld from it. Check the original image: the document may have been altered."],
    NAME_MISMATCH: ["Name mismatch", "bad",
      "The names on two documents don't match closely enough (similarity below 85 of 100)."],
    DOB_MISMATCH: ["DOB mismatch", "bad", "The dates of birth on two documents differ."],
    DOCUMENT_TYPE_MISMATCH: ["Wrong type?", "bad",
      "None of the fields that identify this document type were found. It may be a different document from the one declared."],
    EXTRACTION_FAILED: ["Unreadable", "bad",
      "Nothing usable came back from extraction. Read the image yourself or request another document."],
    FAILED: ["Processing failed", "bad", "The pipeline raised an error; details are in the server log."],
    EXTRACTION_INCOMPLETE: ["Incomplete", "warn",
      "Some fields failed validation and were left empty. The reasons are below."],
    DOCUMENT_EXPIRED: ["Expired", "warn", "The expiry date has passed."],
    PROCESSING: ["Processing", "info", "Still being read."],
  };

  const OUTCOMES = { approve: ["Approved", "ok"], reject: ["Rejected", "bad"], request_document: ["Requested document", "warn"] };
  const CONFIDENCE = { high: "ok", medium: "info", low: "warn", none: "none" };

  const $ = function (id) { return document.getElementById(id); };
  const state = { me: null, queue: [], filter: "attention", app: null };

  function el(tag, props, children) {
    const node = document.createElement(tag);
    Object.entries(props || {}).forEach(function (kv) {
      if (kv[0] === "text") node.textContent = kv[1];
      else if (kv[0] === "class") node.className = kv[1];
      else node.setAttribute(kv[0], kv[1]);
    });
    (children || []).forEach(function (c) { if (c) node.append(c); });
    return node;
  }

  function chip(text, kind) { return el("span", { class: "chip " + kind, text: text }); }

  function flagInfo(code) { return FLAGS[code] || [code, "warn", ""]; }

  function fmtDate(iso) {
    return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  }

  function daysLeft(iso) {
    const ms = new Date(iso) - Date.now();
    if (ms <= 0) return "due now";
    const days = Math.floor(ms / 86400000);
    return days >= 1 ? days + (days === 1 ? " day" : " days") : Math.ceil(ms / 3600000) + " h";
  }

  function humanise(name) {
    const s = name.replace(/_/g, " ");
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  // --- API -----------------------------------------------------------------

  async function api(method, path, body) {
    const response = await fetch(path, {
      method: method,
      credentials: "same-origin",
      headers: body !== undefined ? { "Content-Type": "application/json" } : {},
      body: body !== undefined ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
    if (response.status === 401 && path !== "/staff/login") {
      signedOut();
      throw Object.assign(new Error("signed out"), { status: 401 });
    }
    if (!response.ok) {
      let detail = "";
      try { detail = (await response.json()).detail; } catch (e) { /* not JSON */ }
      throw Object.assign(new Error(typeof detail === "string" ? detail : "HTTP " + response.status), { status: response.status });
    }
    return response.status === 204 ? null : response.json();
  }

  // --- views ---------------------------------------------------------------

  function show(name) {
    document.querySelectorAll(".view").forEach(function (v) { v.hidden = v.id !== "view-" + name; });
    window.scrollTo(0, 0);
  }

  function signedOut() {
    state.me = null;
    $("who").hidden = true;
    show("login");
    $("username").focus();
  }

  async function route() {
    if (!state.me) {
      try {
        state.me = (await api("GET", "/staff/me")).username;
      } catch (e) {
        if (e.status === 503) return showLoginError("Reviewer login isn't set up on this server. Add a reviewer with scripts/add_reviewer.py and set SESSION_SECRET.");
        return; // 401 already showed the login
      }
      $("who-name").textContent = state.me;
      $("who").hidden = false;
    }
    const match = location.hash.match(/^#\/app\/([0-9a-f]{32})$/);
    if (match) return openApplication(match[1]);
    return loadQueue();
  }
  window.addEventListener("hashchange", route);

  // --- sign in ---------------------------------------------------------------

  function showLoginError(message) {
    show("login");
    $("login-error").textContent = message;
    $("login-error").hidden = false;
  }

  $("login-form").addEventListener("submit", async function (event) {
    event.preventDefault();
    const username = $("username").value.trim();
    const password = $("password").value;
    if (!username || !password) return showLoginError("Enter your username and password.");
    const button = this.querySelector("button");
    button.disabled = true;
    try {
      state.me = (await api("POST", "/staff/login", { username: username, password: password })).username;
      $("password").value = "";
      $("login-error").hidden = true;
      $("who-name").textContent = state.me;
      $("who").hidden = false;
      route();
    } catch (e) {
      showLoginError(
        e.status === 401 ? "Wrong username or password." :
        e.status === 429 ? "Too many failed attempts. Try again in 15 minutes." :
        e.status === 503 ? "Reviewer login isn't set up on this server." :
        "Couldn't sign in. Check the server is running."
      );
      $("password").select();
    } finally {
      button.disabled = false;
    }
  });

  $("logout").addEventListener("click", async function () {
    try { await api("POST", "/staff/logout", {}); } catch (e) { /* signed out anyway */ }
    location.hash = "#/";
    signedOut();
  });

  // --- queue ---------------------------------------------------------------

  const FILTERS = {
    attention: function (a) { return !a.decision && a.attention.length > 0; },
    undecided: function (a) { return !a.decision; },
    decided: function (a) { return !!a.decision; },
    all: function () { return true; },
  };

  async function loadQueue() {
    show("queue");
    try {
      state.queue = await api("GET", "/staff/applications");
    } catch (e) {
      if (e.status !== 401) $("queue-empty").textContent = "Couldn't load applications: " + e.message;
      return;
    }
    renderQueue();
  }

  function renderQueue() {
    document.querySelectorAll(".tabs button").forEach(function (tab) {
      const f = tab.dataset.filter;
      tab.setAttribute("aria-selected", String(f === state.filter));
      tab.querySelector(".count").textContent = "(" + state.queue.filter(FILTERS[f]).length + ")";
    });
    const rows = state.queue.filter(FILTERS[state.filter]);
    const body = $("queue-body");
    body.replaceChildren();
    rows.forEach(function (a) {
      const docs = el("td", {}, [
        document.createTextNode(a.document_types.length ? a.document_types.map(function (t) { return DOC_LABELS[t] || t; }).join(", ") : "None yet"),
        el("div", { class: "muted", text: "✓ " + a.documents.done + "   ⏳ " + a.documents.processing + "   ✗ " + a.documents.failed }),
      ]);
      const attention = el("td", {}, a.attention.length
        ? a.attention.map(function (code) { const f = flagInfo(code); return chip(f[0], f[1]); })
        : [chip("Nothing flagged", "ok")]);
      const decision = el("td", {}, [a.decision
        ? chip(OUTCOMES[a.decision.outcome][0], OUTCOMES[a.decision.outcome][1])
        : el("span", { class: "muted", text: "Undecided" })]);
      const row = el("tr", { tabindex: "0", "data-id": a.id }, [
        el("td", { text: fmtDate(a.created_at) }),
        el("td", { text: a.country }),
        docs, attention, decision,
        el("td", { text: daysLeft(a.expires_at) }),
      ]);
      const open = function () { location.hash = "#/app/" + a.id; };
      row.addEventListener("click", open);
      row.addEventListener("keydown", function (e) { if (e.key === "Enter") open(); });
      body.appendChild(row);
    });
    $("queue-empty").textContent = "Nothing here.";
    $("queue-empty").hidden = rows.length > 0;
  }

  document.querySelectorAll(".tabs button").forEach(function (tab) {
    tab.addEventListener("click", function () { state.filter = tab.dataset.filter; renderQueue(); });
  });
  $("refresh").addEventListener("click", loadQueue);

  // --- one application -------------------------------------------------------

  async function openApplication(id) {
    let app;
    try {
      app = await api("GET", "/staff/applications/" + id);
    } catch (e) {
      if (e.status === 404) { alert("That application no longer exists. It may have passed the 7-day limit."); location.hash = "#/"; }
      return;
    }
    state.app = app;
    renderApplication(app);
    show("app");
  }

  function renderApplication(app) {
    const labels = {};
    app.documents.forEach(function (d) { labels[d.id] = DOC_LABELS[d.document_type] || d.document_type; });

    $("app-title").textContent = "Application from " + app.country;
    $("app-meta").textContent = "Created " + fmtDate(app.created_at) + " · deleted in " + daysLeft(app.expires_at) + " · id " + app.id;

    $("packet-flags").replaceChildren.apply($("packet-flags"), app.packet_flags.map(function (f) {
      const info = flagInfo(f.code);
      return el("div", { class: "banner" }, [
        el("strong", { text: info[0] + ": " + f.document_ids.map(function (id) { return labels[id]; }).join(" vs ") }),
        el("div", { class: "detail", text: info[2] + " " + f.message }),
      ]);
    }));

    $("documents").replaceChildren.apply($("documents"), app.documents.map(function (doc) { return renderDocument(app, doc); }));
    if (!app.documents.length) $("documents").append(el("p", { class: "card muted", text: "No documents uploaded yet." }));

    // Decision panel
    $("decision-form").reset();
    $("decision-error").hidden = true;
    const history = $("history");
    history.replaceChildren();
    app.decisions.slice().reverse().forEach(function (d) {
      const o = OUTCOMES[d.outcome];
      history.append(el("li", {}, [chip(o[0], o[1]), document.createTextNode(" by " + d.reviewer + ", " + fmtDate(d.decided_at) + ": "), el("span", { text: d.reason })]));
    });
    if (!app.decisions.length) history.append(el("li", { class: "muted", text: "No decision yet." }));
  }

  function renderDocument(app, doc) {
    const label = DOC_LABELS[doc.document_type] || doc.document_type;
    const card = el("article", { class: "card doc" });

    const status = doc.status === "done" ? chip("Read", "ok") : doc.status === "failed" ? chip("Processing failed", "bad") : chip("Processing", "info");
    card.append(el("div", { class: "doc-head" }, [el("h2", { text: label }), el("span", {}, [status, el("span", { class: "muted", text: " uploaded " + fmtDate(doc.uploaded_at) })])]));

    const src = "/staff/applications/" + app.id + "/documents/" + doc.id + "/image";
    const img = el("img", { src: src, alt: label + " as uploaded", loading: "lazy" });
    img.addEventListener("click", function () { $("zoom-img").src = src; $("zoom-img").alt = img.alt; $("zoom").showModal(); });
    img.addEventListener("error", function () { img.replaceWith(el("div", { class: "no-image", text: "Image unavailable" })); });
    card.append(el("div", {}, [img]));

    const right = el("div");
    if (doc.status === "failed") right.append(el("p", { class: "error", text: doc.error || "Processing failed." }));
    if (doc.status === "processing") right.append(el("p", { class: "muted", text: "Still being read. Refresh in a minute." }));

    const extraction = doc.extraction;
    if (extraction) {
      const document_ = extraction.document;
      const flags = document_.flags || [];
      if (flags.length) {
        right.append(el("ul", { class: "flags" }, flags.map(function (f) {
          const info = flagInfo(f.code);
          return el("li", { class: info[1] }, [
            el("div", { class: "what", text: info[0] + ". " + info[2] }),
            el("pre", { text: f.message }),
          ]);
        })));
      }
      const rows = Object.keys(document_).filter(function (k) {
        return document_[k] && typeof document_[k] === "object" && "confidence" in document_[k];
      }).map(function (name) {
        const f = document_[name];
        const empty = f.value === null || f.value === undefined;
        return el("tr", { class: empty ? "empty" : "" }, [
          el("td", { class: "name", text: humanise(name) }),
          el("td", { text: empty ? "—" : String(f.value) }),
          el("td", { class: "raw", text: f.raw_text || "" }),
          el("td", {}, [chip(f.confidence, CONFIDENCE[f.confidence] || "none")]),
          el("td", { class: "note", text: f.note || "" }),
        ]);
      });
      right.append(el("table", { class: "fields" }, [
        el("thead", {}, [el("tr", {}, ["Field", "Value", "Text on document", "Confidence", "Note"].map(function (h) { return el("th", { text: h }); }))]),
        el("tbody", {}, rows),
      ]));
    }
    card.append(right);
    return card;
  }

  $("decision-form").addEventListener("submit", async function (event) {
    event.preventDefault();
    const chosen = this.querySelector("input[name=outcome]:checked");
    const reason = $("reason").value.trim();
    const error = $("decision-error");
    if (!chosen || reason.length < 3) {
      error.textContent = "Choose an outcome and give a reason (at least 3 characters).";
      error.hidden = false;
      return;
    }
    const button = this.querySelector("button");
    button.disabled = true;
    try {
      state.app = await api("POST", "/staff/applications/" + state.app.id + "/decision", { outcome: chosen.value, reason: reason });
      renderApplication(state.app);
    } catch (e) {
      if (e.status !== 401) { error.textContent = "Couldn't record the decision: " + e.message; error.hidden = false; }
    } finally {
      button.disabled = false;
    }
  });

  route();
})();
