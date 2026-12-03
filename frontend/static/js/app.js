/* ============================================================
   TravelBrain AI — frontend
   Talks to:  POST   /api/travel/stream  { message, thread_id }  (SSE)
              POST   /api/travel  { message, thread_id }  (fallback)
              GET    /api/config          credential status
              POST   /api/config          set session keys
              DELETE /api/config          fall back to server .env
              GET    /health
   ============================================================ */
(function () {
  "use strict";

  /* ---------------- dom ---------------- */

  var $ = function (id) { return document.getElementById(id); };

  var conversation = $("conversation");
  var messages     = $("messages");
  var hero         = $("hero");
  var input        = $("input");
  var composer     = $("composer");
  var sendBtn      = $("sendBtn");
  var builder      = $("builder");
  var toastEl      = $("toast");

  var composerWrap = document.querySelector(".composer-wrap");

  var statusBtn    = $("apiStatus");
  var statusText   = statusBtn.querySelector(".status-text");

  var setupGate    = $("setupGate");
  var gateCreds    = $("gateCreds");
  var gateSub      = $("gateSub");
  var gateSave     = $("gateSave");

  var settingsModal = $("settingsModal");
  var settingsScrim = $("settingsScrim");
  var credList      = $("credList");
  var settingsSave  = $("settingsSave");

  /* ---------------- state ---------------- */

  var THEME_KEY = "travelbrain.theme";

  var threadId = null;   // LangGraph conversation thread for the current trip
  var busy = false;
  var config = null;     // last /api/config payload
  var savingConfig = false;

  /* The graph streams one event per agent as it finishes (see
     /api/travel/stream), so each row below reflects what the backend is
     actually doing - not a timer. */
  var STEPS = [
    { id: "intake_agent",    label: "Understanding your request" },
    { id: "flight_agent",    label: "Researching flights",  research: true },
    { id: "hotel_agent",     label: "Searching hotels",     research: true },
    { id: "weather_agent",   label: "Checking the weather", research: true },
    { id: "itinerary_agent", label: "Drafting the itinerary" },
    { id: "critic_agent",    label: "Reviewing it against your constraints" },
    { id: "final_agent",     label: "Writing your final plan" }
  ];

  var CHECK_LABELS = {
    day_coverage: "Every day planned",
    day_by_day: "Day-by-day plan",
    budget: "Within budget",
    destination: "Right destination",
    weather_awareness: "Weather-aware"
  };

  /* ---------------- utils ---------------- */

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function icon(paths, cls) {
    var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    if (cls) svg.setAttribute("class", cls);
    var p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", paths);
    svg.appendChild(p);
    return svg;
  }

  var toastTimer;
  function toast(msg) {
    toastEl.textContent = msg;
    toastEl.hidden = false;
    requestAnimationFrame(function () { toastEl.classList.add("show"); });
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.classList.remove("show");
      setTimeout(function () { toastEl.hidden = true; }, 250);
    }, 2800);
  }

  function scrollToEnd(smooth) {
    requestAnimationFrame(function () {
      conversation.scrollTo({ top: conversation.scrollHeight, behavior: smooth ? "smooth" : "auto" });
    });
  }

  /* ---------------- theme ---------------- */

  function initTheme() {
    var stored = null;
    try { stored = localStorage.getItem(THEME_KEY); } catch (e) {}
    var prefersLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
    document.documentElement.setAttribute("data-theme", stored || (prefersLight ? "light" : "dark"));
  }

  $("themeToggle").addEventListener("click", function () {
    var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
  });

  /* ============================================================
     credentials / settings
     ============================================================ */

  function isReady() {
    return !!(config && config.ready);
  }

  /* The hero, the setup gate and the composer lock are all driven by one
     question: does the server have live credentials yet? */
  function updateEmptyState() {
    var hasMessages = messages.children.length > 0;
    var ready = isReady();

    setupGate.hidden = ready || hasMessages;
    hero.classList.toggle("is-hidden", !ready || hasMessages);

    composerWrap.classList.toggle("is-locked", !ready);
    input.disabled = !ready || busy;
    sendBtn.disabled = !ready || busy;
  }

  function applyConfig(data) {
    config = data;

    var missing = (data && data.missing) || [];

    if (data && data.ready) {
      statusBtn.setAttribute("data-state", "ok");
      statusText.textContent = "API connected";
      statusBtn.title = "All keys configured — open settings";
    } else {
      statusBtn.setAttribute("data-state", "setup");
      statusText.textContent = "No Live API";
      statusBtn.title = "No API keys configured — open settings";

      var labels = missing.map(function (name) {
        return (data.credentials[name] && data.credentials[name].label) || name;
      });

      gateSub.textContent = labels.length
        ? "The server has no " + joinAnd(labels) + " configured, so the agents cannot run. Add " +
          (labels.length === 1 ? "it" : "them") + " below to start planning."
        : "The server has no API keys configured, so the agents cannot run.";

      renderCreds(gateCreds);
    }

    if (!settingsModal.hidden) renderCreds(credList);

    updateEmptyState();
  }

  function joinAnd(list) {
    if (list.length <= 1) return list[0] || "";
    return list.slice(0, -1).join(", ") + " and " + list[list.length - 1];
  }

  function markUnreachable() {
    config = null;
    statusBtn.setAttribute("data-state", "down");
    statusText.textContent = "API unreachable";
    statusBtn.title = "Could not reach the server";
    updateEmptyState();
  }

  function refreshConfig() {
    return fetch("/api/config", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : Promise.reject(new Error("HTTP " + r.status)); })
      .then(applyConfig)
      .catch(markUnreachable);
  }

  /* Renders one row per credential into the given container, showing where
     the value comes from and letting the user override it for this session.
     Used by both the centred gate and the settings modal, so lookups are
     scoped to the container rather than done by global id. */
  function renderCreds(container) {
    container.innerHTML = "";

    if (!config || !config.credentials) {
      container.appendChild(el("p", "cred-loading", "Loading…"));
      return;
    }

    Object.keys(config.credentials).forEach(function (name) {
      var info = config.credentials[name];

      var row = el("div", "cred");

      var head = el("div", "cred-head");
      head.appendChild(el("label", "cred-label", info.label));

      var badgeText = info.source === "env" ? "From server .env"
                    : info.source === "session" ? "Set for this session"
                    : "Not configured";

      head.appendChild(el("span", "badge badge-" + (info.source || "missing"), badgeText));
      row.appendChild(head);

      row.appendChild(el("p", "cred-hint", info.hint));

      var field = el("div", "cred-field");
      var box = el("input", "cred-input");
      box.type = "password";
      box.placeholder = info.configured ? "•••••••• (leave blank to keep)" : info.placeholder;
      box.autocomplete = "off";
      box.spellcheck = false;
      box.setAttribute("data-cred", name);
      field.appendChild(box);

      var reveal = el("button", "icon-btn sm");
      reveal.type = "button";
      reveal.title = "Show / hide";
      reveal.setAttribute("aria-label", "Show or hide value");
      reveal.appendChild(icon("M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7Z"));
      reveal.addEventListener("click", function () {
        box.type = box.type === "password" ? "text" : "password";
      });
      field.appendChild(reveal);

      row.appendChild(field);

      var err = el("p", "cred-error");
      err.setAttribute("data-error-for", name);
      err.hidden = true;
      row.appendChild(err);

      container.appendChild(row);
    });
  }

  var FIELD_BY_NAME = {
    GROQ_API_KEY: "groq_api_key",
    DATABASE_URL: "database_url"
  };

  var NAME_BY_FIELD = {
    groq_api_key: "GROQ_API_KEY",
    database_url: "DATABASE_URL"
  };

  function openSettings() {
    settingsModal.hidden = false;
    settingsScrim.hidden = false;
    renderCreds(credList);
    refreshConfig();

    var first = credList.querySelector(".cred-input");
    if (first) first.focus();
  }

  function closeSettings() {
    settingsModal.hidden = true;
    settingsScrim.hidden = true;
  }

  function setSavingConfig(state, button) {
    savingConfig = state;
    [settingsSave, gateSave].forEach(function (b) { b.disabled = state; });
    if (button) button.classList.toggle("is-busy", state);
  }

  function saveCredentials(container, button) {
    if (savingConfig) return;

    var payload = {};
    var anything = false;

    container.querySelectorAll(".cred-input").forEach(function (box) {
      var value = box.value.trim();
      if (!value) return;
      anything = true;
      payload[FIELD_BY_NAME[box.getAttribute("data-cred")]] = value;
    });

    container.querySelectorAll(".cred-error").forEach(function (n) { n.hidden = true; });

    if (!anything) {
      toast("Enter a key first.");
      var empty = container.querySelector(".cred-input");
      if (empty) empty.focus();
      return;
    }

    setSavingConfig(true, button);

    fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
      .then(function (response) {
        return response.json().then(function (data) { return { ok: response.ok, data: data }; });
      })
      .then(function (out) {
        if (!out.ok || out.data.success === false) {
          var errors = out.data.errors || {};
          var shown = 0;

          Object.keys(errors).forEach(function (field) {
            var node = container.querySelector('[data-error-for="' + NAME_BY_FIELD[field] + '"]');
            if (node) {
              node.textContent = errors[field];
              node.hidden = false;
              shown++;
            }
          });

          toast(shown ? "Check the highlighted field." : (out.data.error || "Could not save."));
          return;
        }

        applyConfig(out.data);
        toast(out.data.ready ? "Connected." : "Saved — one key still missing.");
      })
      .catch(function () {
        toast("Could not reach the server.");
      })
      .then(function () {
        setSavingConfig(false, button);
      });
  }

  function resetSettings() {
    if (savingConfig) return;
    setSavingConfig(true, settingsSave);

    fetch("/api/config", { method: "DELETE" })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        applyConfig(data);
        renderCreds(credList);
        toast("Session keys cleared.");
      })
      .catch(function () { toast("Could not reach the server."); })
      .then(function () { setSavingConfig(false, settingsSave); });
  }

  $("settingsBtn").addEventListener("click", openSettings);
  statusBtn.addEventListener("click", openSettings);
  $("settingsClose").addEventListener("click", closeSettings);
  settingsScrim.addEventListener("click", closeSettings);
  settingsSave.addEventListener("click", function () { saveCredentials(credList, settingsSave); });
  gateSave.addEventListener("click", function () { saveCredentials(gateCreds, gateSave); });
  $("settingsReset").addEventListener("click", resetSettings);

  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && !settingsModal.hidden) closeSettings();
  });

  /* ============================================================
     message rendering
     ============================================================ */

  function renderUser(text) {
    var wrap = el("div", "msg msg-user");
    wrap.appendChild(el("div", "bubble-user", text));
    messages.appendChild(wrap);
    return wrap;
  }

  /* Agent fields are not always strings: MCP tools return content blocks
     (arrays of {type,text}) and raw tool payloads (objects). Coerce anything
     into renderable text rather than assuming .trim() exists. */
  function toText(value) {
    if (value === null || value === undefined) return "";
    if (typeof value === "string") return value;
    if (typeof value === "number" || typeof value === "boolean") return String(value);

    if (Array.isArray(value)) {
      return value.map(toText).filter(Boolean).join("\n\n");
    }

    if (typeof value === "object") {
      // LangChain / MCP content block shapes
      if (typeof value.text === "string") return value.text;
      if (typeof value.content === "string") return value.content;
      if (Array.isArray(value.content)) return toText(value.content);

      try {
        return "```json\n" + JSON.stringify(value, null, 2) + "\n```";
      } catch (e) {
        return String(value);
      }
    }

    return String(value);
  }

  function mdBlock(source, emptyText) {
    var box = el("div", "md");
    var text = toText(source).trim();

    if (!text) {
      var empty = el("div", "md-empty");
      empty.appendChild(icon("M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"));
      empty.appendChild(el("span", null, emptyText || "No data returned for this section."));
      box.appendChild(empty);
      return box;
    }

    box.innerHTML = window.MD.render(text);
    return box;
  }

  function toolButton(label, pathD, handler) {
    var b = el("button", "icon-btn sm");
    b.type = "button";
    b.title = label;
    b.setAttribute("aria-label", label);
    b.appendChild(icon(pathD));
    b.addEventListener("click", handler);
    return b;
  }

  function plainTextOf(result) {
    return ["# " + (result.__query || "Trip plan"), "", toText(result.answer)].join("\n");
  }

  function renderResult(result) {
    var card = el("article", "card");

    /* head */
    var head = el("div", "card-head");
    var avatar = el("div", "card-avatar");
    avatar.appendChild(icon("M17.8 19.2 16 11l3.5-3.5a2.1 2.1 0 0 0-3-3L13 8 4.8 6.2a.8.8 0 0 0-.8 1.3L8 11l-2 2-2.2-.5a.6.6 0 0 0-.6 1L5 16l2.5 1.8a.6.6 0 0 0 1-.6L8 15l2-2 3.5 4a.8.8 0 0 0 1.3-.8Z"));
    head.appendChild(avatar);

    var titleBox = el("div", "card-title");
    titleBox.appendChild(el("strong", null, "TravelBrain AI"));
    var subtitle = "Plan ready";
    if (typeof result.elapsed_ms === "number") subtitle += " in " + Math.round(result.elapsed_ms / 1000) + "s";
    if (result.llm_calls) subtitle += " · " + result.llm_calls + " LLM calls";
    titleBox.appendChild(el("small", null, subtitle));
    head.appendChild(titleBox);

    var tools = el("div", "card-tools");

    tools.appendChild(toolButton("Copy plan", "M8 4h10a2 2 0 0 1 2 2v10M16 8H6a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V10a2 2 0 0 0-2-2Z", function () {
      var text = plainTextOf(result);
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(
          function () { toast("Plan copied to clipboard"); },
          function () { toast("Could not copy"); }
        );
      } else {
        toast("Clipboard not available");
      }
    }));

    tools.appendChild(toolButton("Download as Markdown", "M12 3v12m0 0 4-4m-4 4-4-4M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2", function () {
      var blob = new Blob([plainTextOf(result)], { type: "text/markdown;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "travelbrain-plan.md";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    }));

    tools.appendChild(toolButton("Print", "M6 9V3h12v6M6 18H4a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-2M6 14h12v7H6z", function () {
      window.print();
    }));

    head.appendChild(tools);
    card.appendChild(head);

    /* one message: the final assembled plan. The per-agent flight, hotel,
       weather and itinerary payloads still come back in the response and
       feed this answer, they are just not surfaced as separate tabs. */
    var chips = tripChips(result.trip);
    if (chips) card.appendChild(chips);

    var body = el("div", "card-body");
    body.appendChild(mdBlock(result.answer, "The agent returned an empty response."));
    card.appendChild(body);

    var review = reviewPanel(result);
    if (review) card.appendChild(review);

    var wrap = el("div", "msg");
    wrap.appendChild(card);
    messages.appendChild(wrap);
    return wrap;
  }

  /* What the intake agent understood - lets the user spot a misread
     constraint before trusting the plan. */
  function tripChips(trip) {
    if (!trip || !trip.destination) return null;

    var row = el("div", "trip-chips");
    row.appendChild(el("span", "chips-label", "Understood as"));

    var budget = trip.budget_amount
      ? Number(trip.budget_amount).toLocaleString() + (trip.budget_currency ? " " + trip.budget_currency : "")
      : null;

    [
      trip.destination,
      trip.origin ? "from " + trip.origin : null,
      trip.duration_days ? trip.duration_days + " days" : null,
      trip.travel_dates,
      trip.travelers ? trip.travelers + (trip.travelers === 1 ? " traveller" : " travellers") : null,
      budget ? "budget " + budget : null,
      trip.budget_tier
    ].forEach(function (text) {
      if (text) row.appendChild(el("span", "trip-chip", text));
    });

    return row;
  }

  /* The critic's checks, plus any agent that fell back to "unavailable". */
  function reviewPanel(result) {
    var critique = result.critique || {};
    var checks = critique.checks || [];
    var errors = result.agent_errors || [];
    if (!checks.length && !errors.length) return null;

    var panel = el("div", "review");
    var head = el("div", "review-head");
    head.appendChild(el("strong", null, "Automated plan review"));

    var badge = el("span", "review-badge", critique.passed ? "Passed" : "Needs attention");
    badge.dataset.ok = critique.passed ? "true" : "false";
    head.appendChild(badge);

    if (result.revisions) {
      head.appendChild(el("span", "review-meta",
        "revised " + result.revisions + "× by the critic"));
    }
    panel.appendChild(head);

    var list = el("ul", "review-checks");
    checks.forEach(function (check) {
      var item = el("li", "review-check");
      item.dataset.state = check.passed ? "pass" : (check.blocking ? "fail" : "warn");
      item.appendChild(el("span", "review-mark", check.passed ? "✓" : (check.blocking ? "✕" : "!")));
      var text = el("div");
      text.appendChild(el("b", null, CHECK_LABELS[check.name] || check.name));
      text.appendChild(el("span", null, check.detail));
      item.appendChild(text);
      list.appendChild(item);
    });
    panel.appendChild(list);

    if (errors.length) {
      var note = el("p", "review-note",
        "Some live data was unavailable, so parts of this plan are general guidance: " +
        errors.map(function (e) { return e.split(":")[0].replace("_agent", ""); }).join(", ") + ".");
      panel.appendChild(note);
    }

    return panel;
  }

  function renderError(message, kind) {
    var card = el("article", "card error-card");
    var body = el("div", "error-body");
    body.appendChild(icon("M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z", "error-ico"));

    var copy = {
      server: {
        title: "The planner could not finish",
        detail: "The request reached the server but the agent run failed. Check the uvicorn console for the full traceback."
      },
      network: {
        title: "Could not reach the server",
        detail: "The request never completed. Check that the server is still running."
      },
      render: {
        title: "The plan came back, but could not be displayed",
        detail: "The agents returned data in an unexpected shape. This is a frontend issue, not an agent failure."
      },
      setup: {
        title: "Missing credentials",
        detail: "Add the required keys in Settings, or set them in the server's .env file."
      }
    }[kind || "server"];

    var textBox = el("div");
    textBox.appendChild(el("strong", null, copy.title));
    textBox.appendChild(el("p", null, copy.detail));
    textBox.appendChild(el("code", null, message));

    if (kind === "setup") {
      var open = el("button", "btn btn-soft btn-sm", "Open settings");
      open.type = "button";
      open.addEventListener("click", openSettings);
      textBox.appendChild(open);
    }

    body.appendChild(textBox);
    card.appendChild(body);

    var wrap = el("div", "msg");
    wrap.appendChild(card);
    messages.appendChild(wrap);
    return wrap;
  }

  /* ---------------- live agent timeline ---------------- */

  function renderTimeline() {
    var card = el("article", "card progress-card");

    var head = el("div", "progress-head");
    var label = el("span", "progress-label", "Starting the agents…");
    var meta = el("span", "progress-meta");
    var timer = el("span", null, "0s");
    meta.appendChild(timer);
    head.appendChild(label);
    head.appendChild(meta);
    card.appendChild(head);

    var list = el("ol", "timeline");
    var rows = {};

    STEPS.forEach(function (step) {
      var row = el("li", "tl-step");
      row.dataset.state = "pending";
      row.appendChild(el("span", "tl-dot"));
      var text = el("div", "tl-text");
      text.appendChild(el("span", "tl-label", step.label));
      var detail = el("span", "tl-detail");
      text.appendChild(detail);
      row.appendChild(text);
      list.appendChild(row);
      rows[step.id] = { row: row, detail: detail, label: step.label };
    });

    card.appendChild(list);

    var wrap = el("div", "msg");
    wrap.appendChild(card);
    messages.appendChild(wrap);

    var started = Date.now();
    var researchDone = {};
    var interval = setInterval(function () {
      timer.textContent = Math.floor((Date.now() - started) / 1000) + "s";
    }, 250);

    function set(id, state, detail) {
      var r = rows[id];
      if (!r) return;
      r.row.dataset.state = state;
      if (detail !== undefined) r.detail.textContent = detail || "";
      if (state === "running") label.textContent = r.label + "…";
    }

    function handle(event) {
      if (event.type === "start") {
        set("intake_agent", "running");
        return;
      }
      if (event.type !== "node") return;

      var failed = event.errors && event.errors.length;
      var node = event.node;

      if (node === "intake_agent") {
        set(node, failed ? "warn" : "done", event.summary || "");
        STEPS.forEach(function (s) { if (s.research) set(s.id, "running"); });
      } else if (node === "flight_agent" || node === "hotel_agent" || node === "weather_agent") {
        set(node, failed ? "warn" : "done", failed ? "Live data unavailable" : "");
        researchDone[node] = true;
        if (researchDone.flight_agent && researchDone.hotel_agent && researchDone.weather_agent) {
          set("itinerary_agent", "running");
        }
      } else if (node === "itinerary_agent") {
        set(node, "done", event.revision ? "Revision " + event.revision : "First draft");
        set("critic_agent", "running");
      } else if (node === "critic_agent") {
        var critique = event.critique || {};
        var checks = critique.checks || [];
        var failedChecks = checks.filter(function (c) { return !c.passed && c.blocking; }).length;
        if (event.next === "revise") {
          set(node, "warn", failedChecks + " issue" + (failedChecks === 1 ? "" : "s") + " found, sending it back");
          set("itinerary_agent", "running", "Rewriting to fix the issues");
        } else {
          set(node, critique.passed ? "done" : "warn",
            critique.passed ? "All checks passed" : failedChecks + " unresolved issue" + (failedChecks === 1 ? "" : "s"));
          set("final_agent", "running");
        }
      } else if (node === "final_agent") {
        set(node, "done");
      }
    }

    return {
      node: wrap,
      handle: handle,
      finish: function () { clearInterval(interval); }
    };
  }

  /* ---------------- streaming transport ---------------- */

  /* POST + SSE. EventSource cannot POST, so the body is read and split on
     blank lines by hand. Resolves with the final "result" event. */
  function streamPlan(payload, onEvent) {
    return fetch("/api/travel/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Accept": "text/event-stream" },
      body: JSON.stringify(payload)
    }).then(function (response) {
      var type = response.headers.get("content-type") || "";

      if (!response.ok || type.indexOf("text/event-stream") === -1 || !response.body) {
        // 4xx/5xx come back as JSON, exactly like /api/travel.
        return readJson(response);
      }

      var reader = response.body.getReader();
      var decoder = new TextDecoder();
      var buffer = "";
      var result = null;

      function pump() {
        return reader.read().then(function (chunk) {
          if (chunk.done) {
            if (!result) throw new Error("The plan stream ended before a result arrived.");
            return result;
          }

          buffer += decoder.decode(chunk.value, { stream: true });
          var blocks = buffer.split("\n\n");
          buffer = blocks.pop();

          for (var i = 0; i < blocks.length; i++) {
            var data = blocks[i].split("\n")
              .filter(function (line) { return line.indexOf("data: ") === 0; })
              .map(function (line) { return line.slice(6); })
              .join("");
            if (!data) continue;

            var event = JSON.parse(data);
            if (event.type === "error") throw new Error(event.error || "The planner failed.");
            if (event.type === "result") result = event;
            onEvent(event);
          }

          return pump();
        });
      }

      return pump();
    });
  }

  function readJson(response) {
    return response.json()
      .catch(function () { throw new Error("Server returned a non-JSON response (HTTP " + response.status + ")"); })
      .then(function (data) {
        if (!response.ok || data.success === false) {
          var err = new Error(data.error || ("Request failed with HTTP " + response.status));
          // 428 Precondition Required = a credential is missing.
          if (response.status === 428) err.__kind = "setup";
          throw err;
        }
        return data;
      });
  }

  /* ---------------- sending ---------------- */

  function setBusy(state) {
    busy = state;
    sendBtn.classList.toggle("is-busy", state);
    updateEmptyState();
  }

  function send(text) {
    if (busy) return;

    var message = String(text == null ? input.value : text).trim();
    if (!message) return;

    if (!isReady()) {
      toast("No live API — add your keys first.");
      updateEmptyState();
      return;
    }

    input.value = "";
    autosize();
    setBusy(true);

    renderUser(message);
    updateEmptyState();
    var timeline = renderTimeline();
    scrollToEnd(true);

    streamPlan({ message: message, thread_id: threadId }, timeline.handle)
      .catch(function (e) {
        if (!e.__kind && e instanceof TypeError) e.__kind = "network";
        throw e;
      })
      .then(function (data) {
        timeline.finish();
        timeline.node.remove();

        data.__query = message;
        threadId = data.thread_id || threadId;

        // A rendering bug here must not be reported as an agent failure.
        try {
          renderResult(data);
        } catch (e) {
          console.error("renderResult failed", e, data);
          renderError(e.message || String(e), "render");
        }

        scrollToEnd(true);
      })
      .catch(function (err) {
        timeline.finish();
        if (timeline.node.parentNode) timeline.node.remove();
        renderError(err.message || String(err), err.__kind || "server");
        scrollToEnd(true);
        refreshConfig();
      })
      .then(function () {
        setBusy(false);
        input.focus();
      });
  }

  /* ---------------- trips ---------------- */

  function startNewTrip() {
    if (busy) { toast("Wait for the current plan to finish."); return; }
    threadId = null;
    messages.innerHTML = "";
    updateEmptyState();
    if (isReady()) input.focus();
  }

  $("newTripBtn").addEventListener("click", startNewTrip);

  /* ---------------- composer ---------------- */

  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 200) + "px";
  }

  input.addEventListener("input", autosize);

  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });

  composer.addEventListener("submit", function (e) {
    e.preventDefault();
    send();
  });

  document.querySelectorAll(".suggestion").forEach(function (btn) {
    btn.addEventListener("click", function () {
      send(btn.getAttribute("data-prompt"));
    });
  });

  /* ---------------- trip builder ---------------- */

  var builderToggle = $("builderToggle");

  builderToggle.addEventListener("click", function () {
    var show = builder.hidden;
    builder.hidden = !show;
    builderToggle.classList.toggle("is-on", show);
    if (show) $("fFrom").focus();
  });

  document.querySelectorAll("#interestChips .chip").forEach(function (chip) {
    chip.addEventListener("click", function () { chip.classList.toggle("on"); });
  });

  $("builderClear").addEventListener("click", function () {
    ["fFrom", "fTo", "fDate", "fDays", "fPeople", "fBudget"].forEach(function (id) { $(id).value = ""; });
    document.querySelectorAll("#interestChips .chip").forEach(function (c) { c.classList.remove("on"); });
  });

  $("builderApply").addEventListener("click", function () {
    var from    = $("fFrom").value.trim();
    var to      = $("fTo").value.trim();
    var date    = $("fDate").value;
    var days    = $("fDays").value.trim();
    var people  = $("fPeople").value.trim();
    var budget  = $("fBudget").value.trim();

    var interests = [];
    document.querySelectorAll("#interestChips .chip.on").forEach(function (c) {
      interests.push(c.getAttribute("data-value"));
    });

    if (!to) {
      toast("Add a destination first.");
      $("fTo").focus();
      return;
    }

    var parts = ["Plan a"];
    if (days) parts.push(days + " day");
    parts.push("trip to " + to);
    if (from) parts.push("from " + from);

    if (date) {
      var d = new Date(date + "T00:00:00");
      if (!isNaN(d)) {
        parts.push("departing " + d.toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" }));
      }
    }

    if (people) parts.push("for " + people + (people === "1" ? " traveller" : " travellers"));
    if (budget) parts.push("with a budget of " + budget);
    if (interests.length) parts.push("focused on " + interests.join(", "));

    var sentence = parts.join(" ") + ". Find flights, hotels, the weather outlook and a day-by-day itinerary.";

    input.value = sentence;
    autosize();
    builder.hidden = true;
    builderToggle.classList.remove("is-on");
    input.focus();
  });

  /* ---------------- boot ---------------- */

  initTheme();
  updateEmptyState();
  refreshConfig().then(function () {
    if (isReady()) input.focus();
  });
  setInterval(refreshConfig, 60000);
  autosize();
})();
