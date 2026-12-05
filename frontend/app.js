/** Streamlined live dashboard orchestrator: hand slots, header status, render loop, shortcuts, and WebSocket. */
function buildCardSlot(card, elixir, isSelected, isGhost = false) {
  const isUntaught = card.card == null && card.cost == null;
  const unaffordable = card.cost != null && elixir < card.cost;
  const cls = [
    "card",
    card.card ? "selectable" : "",
    isSelected ? "selected" : "",
    isGhost ? "voice-ghost" : "",
    unaffordable ? "unaffordable" : "",
    isUntaught ? "untaught" : "",
  ].filter(Boolean).join(" ");

  const btn = item("button", "", cls);
  btn.type = "button";
  btn.setAttribute("aria-pressed", String(isSelected));
  const confPct = Math.round((card.confidence || 0) * 100);
  if (card.card) {
    btn.setAttribute(
      "aria-label",
      `Slot ${card.slot}: ${card.card}, ${card.cost} elixir, ${confPct}% confidence${unaffordable ? ", unaffordable" : ""}${isSelected ? ", selected" : ""}`
    );
  } else {
    btn.disabled = true;
    btn.setAttribute("aria-label", isUntaught ? `Slot ${card.slot}: untaught card slot` : `Slot ${card.slot}: low recognition confidence`);
  }

  const top = item("div", "", "card-top");
  top.append(item("span", String(card.slot), "card-hotkey"));
  if (card.cost != null) top.append(item("span", String(card.cost), "card-cost"));
  btn.append(top);
  btn.append(item("div", card.card ?? "Unknown", "card-name"));
  btn.append(item("div", isUntaught ? "Untaught" : card.card == null ? "Low conf" : `${confPct}%`, "card-conf"));

  if (card.cost != null && card.cost > 0) {
    const pct = Math.min(100, Math.max(0, (elixir / card.cost) * 100));
    const bar = item("div", "", "card-fill");
    const fill = item("i");
    fill.style.width = pct.toFixed(0) + "%";
    bar.append(fill);
    btn.append(bar);
  }

  if (card.card) {
    btn.title = `Hotkey ${card.slot} · Select ${card.card}`;
    btn.onclick = () => {
      selectedCard = selectedCard === card.card ? null : card.card;
      if (latestData) render(latestData);
    };
  }
  return btn;
}

function buildQueueRow(cmd, mode, state, isCurrent, waitRemaining, waitTimeout) {
  const li = item("li", "", "queue-row");
  const left = item("div", "", "queue-row-main");
  left.append(item("span", modeShortTag(mode), "queue-mode-tag"), item("strong", `${cmd.card} → ${cmd.position?.zone || "?"}`));
  const needCost = state?.hand?.find(c => c.card === cmd.card)?.cost;
  const waitingElixir = isCurrent && needCost != null && state.elixir < needCost;

  let pillText = isCurrent ? "DEPLOYING" : "QUEUED";
  let pillCls = isCurrent ? "deploying" : "queued";
  if (waitingElixir) {
    const rem = waitRemaining != null ? waitRemaining.toFixed(1) : Math.min(waitTimeout || 8, Math.max(0, (needCost - state.elixir) * 2.8)).toFixed(1);
    pillText = `WAITING ELIXIR · ${rem}s / ${(waitTimeout || 8).toFixed(0)}s`;
    pillCls = "waiting";
  } else if (isCurrent && mode === "Dry Run") {
    pillText = "DRY PREVIEW";
  }

  li.append(left, item("span", pillText, `queue-status-pill ${pillCls}`));
  return li;
}

function historyLabel(row) {
  if (row.tag) return row.tag.toUpperCase();
  if (row.status === "success") return "VERIFIED";
  if (row.status === "input_sent") return "SENT";
  if (row.status === "simulated") return "SIMULATED";
  if (row.status === "unconfirmed") return "UNCONFIRMED";
  if (row.status === "rejected") return /requires \d+ elixir/i.test(row.message || "") ? "TIMEOUT" : "BLOCKED";
  return row.status.toUpperCase();
}

const GHOST_ROW_MAP = {
  a: 0, ay: 0, eh: 0, hey: 0, alpha: 0,
  b: 1, be: 1, bee: 1, bravo: 1,
  c: 2, see: 2, sea: 2, charlie: 2,
  d: 3, dee: 3, the: 3, they: 3, delta: 3,
  e: 4, ee: 4, he: 4, echo: 4,
  f: 5, ef: 5, if: 5, of: 5, off: 5, foxtrot: 5,
  g: 6, gee: 6, ji: 6, golf: 6,
  h: 7, aitch: 7, age: 7, edge: 7, each: 7, etch: 7, itch: 7, hotel: 7,
};
const GHOST_COL_MAP = {
  "1": 1, one: 1, won: 1,
  "2": 2, two: 2, to: 2, too: 2,
  "3": 3, three: 3, tree: 3, free: 3,
  "4": 4, four: 4, for: 4, or: 4, fore: 4,
  "5": 5, five: 5, fine: 5,
  "6": 6, six: 6, sick: 6, sax: 6, fix: 6, sticks: 6,
};
const GHOST_NAMED_ZONES = {
  "left bridge": [0.20, 0.53], "bridge left": [0.20, 0.53],
  "right bridge": [0.80, 0.53], "bridge right": [0.80, 0.53],
  middle: [0.50, 0.65], mid: [0.50, 0.65], center: [0.50, 0.65],
  left: [0.24, 0.68], right: [0.76, 0.68],
  "back left": [0.18, 0.92], "back right": [0.82, 0.92], "back center": [0.50, 0.96],
};
const GHOST_CARD_HINTS = {
  knight: "Knight", night: "Knight", nine: "Knight",
  archer: "Archers", archers: "Archers", arch: "Archers",
  arrow: "Arrows", arrows: "Arrows",
  fire: "Fireball", fireball: "Fireball",
  giant: "Giant", john: "Giant",
  minion: "Minions", minions: "Minions", million: "Minions", millions: "Minions",
  musket: "Musketeer", musketeer: "Musketeer", musk: "Musketeer",
  mini: "Mini P.E.K.K.A", pekka: "Mini P.E.K.K.A", becca: "Mini P.E.K.K.A", pecker: "Mini P.E.K.K.A", picker: "Mini P.E.K.K.A",
  valk: "Valkyrie", valkyrie: "Valkyrie",
};

function clearVoiceGhost() {
  Object.assign(voiceGhostState, { card: null, rowIdx: null, rowLetter: null, colIdx: null, zone: null, x: null, y: null, updatedAt: 0 });
  clearTimeout(voiceGhostTimer);
  if (latestData) {
    renderArenaSection(latestData, latestData.mode !== "Simulation");
    renderVoiceGhost(latestData);
  }
}

function updateVoiceGhost(text, isFinal, data) {
  const words = String(text || "").toLowerCase().replace(/[^a-z0-9 ]/g, " ").trim().split(/\s+/).filter(Boolean);
  if (!words.length) {
    clearVoiceGhost();
    return;
  }
  const activeHand = (data?.state?.hand || []).map(h => h.card).filter(Boolean);
  let matchedCard = null;
  for (const cardName of activeHand) {
    const low = cardName.toLowerCase();
    if (words.some(w => low.includes(w) && w.length >= 3)) {
      matchedCard = cardName;
      break;
    }
  }
  if (!matchedCard) {
    for (const w of words) {
      const hint = GHOST_CARD_HINTS[w];
      if (hint && (!activeHand.length || activeHand.includes(hint))) {
        matchedCard = hint;
        break;
      }
    }
  }

  let rowIdx = null;
  let colIdx = null;
  let zone = null;
  let gx = null;
  let gy = null;
  const last = words[words.length - 1];
  const prev = words.length >= 2 ? words[words.length - 2] : "";
  const joined = words.join(" ");
  for (const [zName, [zx, zy]] of Object.entries(GHOST_NAMED_ZONES)) {
    if (joined.endsWith(zName)) {
      zone = zName;
      gx = zx;
      gy = zy;
      break;
    }
  }
  if (gx == null) {
    if (last === "before") {
      rowIdx = 1; colIdx = 4; zone = "B4";
    } else if (/^[a-h][1-6]$/.test(last)) {
      rowIdx = "abcdefgh".indexOf(last[0]);
      colIdx = Number(last[1]);
      zone = last.toUpperCase();
    } else if (prev in GHOST_ROW_MAP && last in GHOST_COL_MAP) {
      rowIdx = GHOST_ROW_MAP[prev];
      colIdx = GHOST_COL_MAP[last];
      zone = "ABCDEFGH"[rowIdx] + colIdx;
    } else if (last in GHOST_ROW_MAP && !(words.length === 1 && matchedCard)) {
      rowIdx = GHOST_ROW_MAP[last];
    } else if (words.length >= 2 && last === "f" && prev in { e: 1, ee: 1, he: 1 }) {
      rowIdx = 5;
    }
  }

  Object.assign(voiceGhostState, {
    card: matchedCard,
    rowIdx,
    rowLetter: rowIdx != null ? "ABCDEFGH"[rowIdx] : null,
    colIdx,
    zone,
    x: gx,
    y: gy,
    updatedAt: Date.now(),
  });
  clearTimeout(voiceGhostTimer);
  voiceGhostTimer = setTimeout(clearVoiceGhost, isFinal ? 380 : 2100);
}

byId("stop").onclick = handle(() => post("emergency-stop"));
byId("resume").onclick = handle(() => {
  micPausedByUser = false;
  micAutoStarted = false;
  return post("resume");
});
byId("clear").onclick = handle(() => post("queue/clear"));

function renderTopBar(data, phoneMode) {
  const {state} = data;
  byId("topbar").classList.toggle("stopped", data.stopped);
  byId("stop-banner-label").hidden = !data.stopped;
  byId("resume").hidden = !data.stopped;

  const phoneLabel = phoneMode ? (data.device_model || data.device_serial || "SM A266B") : "Phone Offline";
  const color = data.stopped ? "red" : (phoneMode && state.connected ? (state.match_active ? "green" : "amber") : "amber");
  const suffix = data.stopped ? "STOPPED"
    : !phoneMode ? "Reconnect Phone"
      : !state.connected ? "Reconnecting…"
        : state.match_active ? "Live Battle"
          : "Standby";
  setStatusChip("dot-phone", "status-phone", color, `${data.mode} · ${phoneLabel} · ${suffix}`);
}

function renderArenaSection(data, phoneMode) {
  const {state} = data;
  byId("feed-heading").textContent = phoneMode ? "Live" : "Offline";
  byId("arena").classList.toggle("phone-mode", phoneMode);

  const pill = byId("stream-pill");
  const fpsText = data.capture_fps ? `${Math.round(data.capture_fps)} fps` : "USB";
  pill.textContent = phoneMode ? fpsText : "Offline";
  pill.className = "stream-pill mono" + (state.match_active ? " battle" : !data.frame_available ? " warn" : "");

  const towerPill = byId("tower-status-pill");
  if (towerPill) {
    const ld = Boolean(state.enemy_left_destroyed);
    const rd = Boolean(state.enemy_right_destroyed);
    towerPill.textContent = !state.match_active ? "Towers: —"
      : ld && rd ? "L+R Down (C1–D6)"
        : ld ? "L Down (C1–D3)"
          : rd ? "R Down (C4–D6)"
            : "L: Alive · R: Alive";
    towerPill.className = "stream-pill mono" + (ld || rd ? " battle" : "");
  }

  const showUnavailable = !phoneMode || !data.frame_available;
  byId("feed-state-card").hidden = !showUnavailable;
  if (showUnavailable) {
    byId("feed-state-kicker").textContent = phoneMode ? "CONNECTING" : "DISCONNECTED";
    byId("feed-state-title").textContent = phoneMode ? "Connecting to SM A266B…" : "Phone Not Connected";
    byId("feed-state-reason").textContent = data.controller_error || "Connect SM A266B via USB and click Reconnect Phone.";
  }

  const ghostActive = voiceGhostState.updatedAt && (Date.now() - voiceGhostState.updatedAt < 2500);
  byId("hand").replaceChildren(...state.hand.map(card => buildCardSlot(
    card,
    state.elixir,
    Boolean(card.card && selectedCard === card.card),
    Boolean(ghostActive && card.card && voiceGhostState.card === card.card),
  )));
  renderTerritoryState(data);
  renderVoiceGhost(data);

  const elixirAvailable = state.connected && (state.simulated || state.match_active || state.elixir_confidence >= 0.5);
  byId("amount").textContent = elixirAvailable ? `${state.elixir.toFixed(1)} / 10` : "— / 10";
  byId("elixir").value = elixirAvailable ? state.elixir : 0;
  byId("elixir-bar").classList.toggle("unavailable", !elixirAvailable);
  byId("elixir-bar").setAttribute("aria-valuenow", elixirAvailable ? state.elixir.toFixed(1) : "0");
  byId("elixir-bar").setAttribute("aria-valuetext", elixirAvailable ? `${state.elixir.toFixed(1)} of 10 elixir` : "Elixir unavailable");
  byId("elixir-state-tag").hidden = elixirAvailable;
  byId("elixir-state-tag").textContent = !state.connected ? "Disconnected" : "Out of battle";
  byId("elixir-fill").style.width = elixirAvailable ? Math.min(100, Math.max(0, state.elixir * 10)).toFixed(1) + "%" : "0%";

  const camera = byId("capture");
  camera.hidden = !phoneMode || !data.frame_available;
  if (camera.hidden) {
    camera.removeAttribute("src");
    delete camera.dataset.frame;
  } else {
    const frameKey = data.preview_video ? "video-0" : `${data.frame_id}-0`;
    if (camera.dataset.frame !== frameKey && Date.now() >= previewRetryAt) {
      camera.dataset.frame = frameKey;
      camera.src = data.preview_video ? "/api/preview?debug=0" : `/api/frame?debug=0&v=${frameKey}`;
    }
  }
}

function renderVoiceAndAI(data) {
  const {state} = data;
  const listenBtn = byId("listen-toggle");
  const listenLabel = byId("listen-label");
  if (listenLabel) {
    listenLabel.textContent = data.listening ? "Always Listening: On (Nearby Only)" : "Always Listening: Off";
  } else {
    listenBtn.textContent = data.listening ? "Always Listening: On (Nearby Only)" : "Always Listening: Off";
  }
  listenBtn.classList.toggle("listening", data.listening);
  listenBtn.setAttribute("aria-pressed", String(Boolean(data.listening)));
  if (!data.listening && !data.stopped && !micAutoStarted && !micPausedByUser) {
    micAutoStarted = true;
    startContinuousMic().catch(err => {
      if (byId("error")) byId("error").textContent = err.message;
    });
  }
  const micVal = data.listening ? (data.mic_level || 0) : 0;
  byId("mic-level").value = micVal;
  byId("mic-level-val").textContent = `${micVal}%`;
  if (data.device_serial) selectedPhone = data.device_serial;

  const threats = state.enemy_threats || [];
  byId("ai-threat-pill").classList.toggle("active", threats.length > 0);
  byId("ai-threat-pill").textContent = threats.length ? `Enemy: ${threats.map(t => t.zone).join(", ")}` : "No threats";
  const rec = data.ai_suggestion;
  byId("ai-suggest-text").textContent = rec ? `${rec.card} → ${rec.zone} · ${rec.reason}` : "Waiting for enemy or 7+ elixir to attack";
  byId("ai-play-btn").disabled = !rec || data.stopped;

  const autoOn = Boolean(data.auto_counter);
  byId("ai-auto-btn").classList.toggle("auto-on", autoOn);
  byId("ai-auto-btn").setAttribute("aria-pressed", String(autoOn));
  byId("ai-auto-btn").textContent = autoOn ? "Auto: On" : "Auto: Off";
  renderMarkers(data);
}

function buildNextPriorityRow(nextCmd) {
  const li = item("li", "", "queue-row next-priority");
  const left = item("div", "", "queue-row-main");
  left.append(item("span", "NEXT PRIORITY", "queue-mode-tag next-tag"), item("strong", `${nextCmd.card} → ${nextCmd.position?.zone || "?"}`));
  const cancelBtn = item("button", "Cancel", "mini-btn danger-subtle");
  cancelBtn.type = "button";
  cancelBtn.onclick = handle(() => del("next"));
  li.append(left, cancelBtn);
  return li;
}

function renderQueueAndEvents(data) {
  const {state, history} = data;
  const pending = data.pending || [];
  const nextCmd = data.next_command || null;
  const hasActiveQueue = Boolean(data.current || pending.length || nextCmd);
  const activeCount = (data.current ? 1 : 0) + pending.length + (nextCmd ? 1 : 0);
  byId("pending").textContent = data.stopped && !hasActiveQueue ? "Stopped"
    : !hasActiveQueue ? "empty" : `${activeCount} active`;

  const queueList = byId("active-queue-list");
  queueList.hidden = !hasActiveQueue;
  if (hasActiveQueue) {
    const queueItems = [];
    if (nextCmd) queueItems.push(buildNextPriorityRow(nextCmd));
    if (data.current) queueItems.push(buildQueueRow(data.current, data.mode, state, true, data.wait_remaining_s, data.wait_timeout_s));
    pending.forEach(cmd => queueItems.push(buildQueueRow(cmd, data.mode, state, false, null, data.wait_timeout_s)));
    queueList.replaceChildren(...queueItems);
    if (data.current && data.wait_remaining_s != null) {
      setLifecycle("waiting", `${data.current.card} → waiting elixir (${data.wait_remaining_s.toFixed(1)}s)`, "wait");
    }
  }

  byId("clear").hidden = !pending.length;
  const recentRows = history.slice(0, 5);
  byId("queue-card").classList.toggle("collapsed", !hasActiveQueue && !recentRows.length);
  byId("queue-card").classList.toggle("expanded", hasActiveQueue || recentRows.length > 0);
  byId("history").hidden = recentRows.length === 0;
  byId("history").replaceChildren(...recentRows.map(row => {
    const tagCls = row.tag === "Leak Shield" ? " hist-tag-leak" : row.tag === "Auto-Aim" ? " hist-tag-aim" : "";
    const li = item("li", "", `hist-${row.status}${tagCls}`);
    const left = item("div", "", "hist-left");
    left.append(item("span", historyLabel(row), "pill"), item("span", `${row.card} · ${formatError(row.message)}`));
    li.append(left, item("span", ms(row.total_latency_ms), "muted mono"));
    return li;
  }));

  if (history.length && history[0].command_id !== lastAnimatedCmdId) {
    lastAnimatedCmdId = history[0].command_id;
    const latest = history[0];
    if (["simulated", "success", "input_sent"].includes(latest.status)) {
      const label = latest.status === "success" ? "Verified ✓" : latest.status === "input_sent" ? "Sent ✓" : "Simulated ✓";
      setLifecycle(latest.status, `${latest.card} → ${latest.position.zone} · ${label}`, "ok");
      if ((markerExpiry.get(latest.command_id) || 0) > Date.now()) {
        flashArenaTarget(latest.position);
        showDeployPointer(latest.card, latest.position);
      }
    } else if (["rejected", "failed", "unconfirmed", "cancelled"].includes(latest.status)) {
      setLifecycle(latest.status, `${latest.card} · ${historyLabel(latest)} ✗`, "err");
      byId("error").textContent = formatError(latest.message);
      hideDeployPointer();
    }
  }

  for (const event of data.events) {
    if (event.sequence <= latestEvent) continue;
    if (event.type === "parsed") {
      byId("error").textContent = "";
      setLifecycle("parsed", `Parsed ${event.count} action`, "");
    } else if (event.type === "next_armed") {
      byId("error").textContent = "";
      setLifecycle("next", `NEXT ${event.card} → ${event.zone} · Armed`, "wait");
    } else if (event.type === "next_promoted") {
      setLifecycle("next", `NEXT ${event.card} → ${event.zone} · PRIORITY DEPLOY`, "ok");
    } else if (event.type === "next_cleared") {
      setLifecycle("idle", "Next cleared", "");
    } else if (event.type === "leak_shield") {
      setLifecycle("leak", `Leak Shield · ${event.card} → ${event.zone}`, "ok");
    } else if (event.type === "auto_aim") {
      setLifecycle("aim", `Auto-Aim · ${event.card} → ${event.zone}`, "ok");
    } else if (event.type === "auto_counter") {
      setLifecycle("auto", event.enabled ? "Auto Play: On ✓" : "Auto Play: Off", event.enabled ? "ok" : "");
    } else if (event.type === "transcription") {
      const tEl = byId("transcript");
      const confPill = byId("asr-conf-pill");
      tEl.textContent = `"${event.text}"`;
      tEl.classList.toggle("partial", !event.final);
      confPill.hidden = !(event.final && event.confidence != null);
      if (!confPill.hidden) confPill.textContent = `${Math.round(event.confidence * 100)}%`;
      setLifecycle("heard", event.final ? "Heard · Parsing" : "Listening…", "");
      updateVoiceGhost(event.text, Boolean(event.final), data);
      renderArenaSection(data, data.mode !== "Simulation");
    } else if (event.type === "voice_error") {
      byId("error").textContent = formatError(event.message);
      setLifecycle("error", "Not understood ✗", "err");
      clearVoiceGhost();
    }
    latestEvent = event.sequence;
  }
}

function render(data) {
  latestData = data;
  const phoneMode = data.mode !== "Simulation";
  renderTopBar(data, phoneMode);
  renderArenaSection(data, phoneMode);
  renderVoiceAndAI(data);
  renderQueueAndEvents(data);
}

/* ---------------- GLOBAL SHORTCUTS, OBSERVERS & WEBSOCKET ---------------- */
function isTypingElement(el) {
  return el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable);
}

window.addEventListener("keydown", async event => {
  if (event.key === "Escape") {
    post("emergency-stop").catch(err => { if (byId("error")) byId("error").textContent = err.message; });
    return;
  }
  if (isTypingElement(document.activeElement)) return;
  if (["1", "2", "3", "4"].includes(event.key)) {
    const card = latestData?.state?.hand?.[Number(event.key) - 1];
    if (card?.card) {
      selectedCard = selectedCard === card.card ? null : card.card;
      render(latestData);
    }
    return;
  }
  if (event.key === "Enter") {
    event.preventDefault();
    byId("text").focus();
  }
});

byId("capture").onload = () => { if (latestData) renderMarkers(latestData); };
byId("capture").onerror = () => { delete byId("capture").dataset.frame; previewRetryAt = Date.now() + 750; };
if (typeof ResizeObserver === "function") {
  new ResizeObserver(() => { if (latestData) renderMarkers(latestData); }).observe(byId("arena"));
}
window.addEventListener("resize", () => { if (latestData) renderMarkers(latestData); });

function connect() {
  latestEvent = 0;
  const socket = new WebSocket((location.protocol === "https:" ? "wss:" : "ws:") + "//" + location.host + "/ws/events");
  socket.onmessage = event => render(JSON.parse(event.data));
  socket.onclose = () => {
    setStatusChip("dot-phone", "status-phone", "amber", "Reconnecting…");
    setTimeout(connect, 1000);
  };
}
connect();
