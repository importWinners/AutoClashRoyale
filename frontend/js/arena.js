/** Arena geometry, calibrated A1-H6 grid overlay, touch input, and live markers. */
function imageBoxRect(img, container) {
  const cw = container.clientWidth;
  const ch = container.clientHeight;
  const nw = img.naturalWidth || 1080;
  const nh = img.naturalHeight || 2340;
  if (!cw || !ch) return {left: 0, top: 0, width: cw, height: ch};
  const scale = Math.min(cw / nw, ch / nh);
  const width = nw * scale;
  const height = nh * scale;
  return {left: (cw - width) / 2, top: (ch - height) / 2, width, height};
}

function arenaRect(data = latestData) {
  const arenaEl = byId("arena");
  const w = arenaEl.clientWidth;
  const h = arenaEl.clientHeight;
  const phoneVisible = data && data.mode !== "Simulation" && data.frame_available && data.calibration?.arena;
  if (!phoneVisible) {
    return {left: 0, top: 0, width: w, height: h, screenLeft: 0, screenTop: 0, screenWidth: w, screenHeight: h};
  }
  const rect = imageBoxRect(byId("capture"), arenaEl);
  const [al, at, ar, ab] = data.calibration.arena;
  return {
    left: rect.left + al * rect.width,
    top: rect.top + at * rect.height,
    width: (ar - al) * rect.width,
    height: (ab - at) * rect.height,
    screenLeft: rect.left,
    screenTop: rect.top,
    screenWidth: rect.width,
    screenHeight: rect.height,
  };
}

function layoutArenaGrid(data = latestData) {
  const grid = byId("arena-grid");
  if (!grid || grid.hidden) return;
  const box = arenaRect(data);
  Object.assign(grid.style, {
    left: box.left + "px",
    top: box.top + "px",
    width: Math.max(0, box.width) + "px",
    height: Math.max(0, box.height) + "px",
  });
}

function flashArenaTarget(position) {
  const flash = byId("grid-flash");
  if (!flash || !position) return;
  const box = arenaRect(latestData);
  flash.style.left = (box.left + position.x * box.width) + "px";
  flash.style.top = (box.top + position.y * box.height) + "px";
  flash.hidden = false;
  clearTimeout(flash._timer);
  flash._timer = setTimeout(() => { flash.hidden = true; }, 520);
}

function showDeployPointer(card, position) {
  const el = byId("deploy-pointer");
  if (!el || !position) return;
  const box = arenaRect(latestData);
  el.style.left = (box.left + position.x * box.width) + "px";
  el.style.top = (box.top + position.y * box.height) + "px";
  const prefix = latestData?.mode === "Dry Run" ? "[Dry] " : "";
  el.querySelector("span").textContent = `${prefix}${card} → ${position.zone}`;
  el.hidden = false;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.hidden = true; }, MARKER_TTL_MS);
}

function hideDeployPointer() {
  const el = byId("deploy-pointer");
  if (!el) return;
  clearTimeout(el._timer);
  el.hidden = true;
}

function showTouchRipple(clientX, clientY) {
  const ripple = byId("touch-ripple");
  const rect = byId("arena").getBoundingClientRect();
  if (!ripple) return;
  ripple.style.left = (clientX - rect.left) + "px";
  ripple.style.top = (clientY - rect.top) + "px";
  ripple.hidden = false;
  clearTimeout(ripple._timer);
  ripple._timer = setTimeout(() => { ripple.hidden = true; }, 450);
}

function createGridCell(label, gx, gy, rowIdx) {
  const cell = document.createElement("button");
  cell.type = "button";
  cell.className = "grid-cell" + (rowIdx === 3 ? " river-top" : "") + (rowIdx === 4 ? " river-bot" : "");
  cell.dataset.label = label;
  cell.dataset.gx = String(gx);
  cell.dataset.gy = String(gy);
  cell.setAttribute("aria-label", `Grid cell ${label}`);
  cell.title = `Click: Deploy at ${label} · Shift+Click: Draft command`;
  cell.append(item("span", label, "cell-label"));

  cell.onpointerenter = () => {
    const hud = byId("hover-target-hud");
    if (hud && !(mouseMode === "touch" && latestData?.mode !== "Simulation")) {
      const card = activeCardName();
      const access = cellAccessState(gx, gy, card, latestData);
      const suffix = access === "pocket" ? " · Pocket Open" : access === "locked" ? " · Locked" : "";
      hud.textContent = `${card} → ${label}${suffix}`;
      hud.hidden = false;
    }
  };

  cell.onclick = async event => {
    if (mouseMode === "touch" && latestData?.mode !== "Simulation") return;
    const card = activeCardName();
    if (event.shiftKey) {
      const input = byId("text");
      const cur = input.value.trim();
      input.value = cur ? `${cur.replace(/\s+[A-Ha-h][1-6]$/, "")} ${label}` : `${card} ${label}`;
      input.focus();
      return;
    }
    latestPointer = {zone: label, x: gx, y: gy};
    showDeployPointer(card, latestPointer);
    flashArenaTarget(latestPointer);
    setLifecycle("queued", `${card} → ${label} · queued`, "wait");
    byId("error").textContent = "";
    try {
      await post("commands", {text: `${card} ${label}`, pointer: latestPointer});
    } catch (error) {
      byId("error").textContent = formatError(error.message);
      setLifecycle("error", `${card} → ${label} ✗`, "err");
    }
  };
  return cell;
}

function buildArenaGrid() {
  const grid = byId("arena-grid");
  if (!grid) return;
  const rows = "ABCDEFGH";
  const cells = [];
  for (let r = 0; r < rows.length; r++) {
    for (let c = 1; c <= 6; c++) {
      const gx = Number(((c - 0.5) / 6).toFixed(4));
      const gy = Number(((r + 0.5) / 8).toFixed(4));
      cells.push(createGridCell(rows[r] + c, gx, gy, r));
    }
  }
  grid.replaceChildren(...cells);
}
buildArenaGrid();

if (byId("toggle-grid")) {
  byId("toggle-grid").onclick = () => {
    const grid = byId("arena-grid");
    const btn = byId("toggle-grid");
    grid.hidden = !grid.hidden;
    btn.classList.toggle("active", !grid.hidden);
    btn.setAttribute("aria-pressed", String(!grid.hidden));
    if (latestData) layoutArenaGrid(latestData);
  };
}

function coordsFromEvent(event) {
  const arenaRectBox = byId("arena").getBoundingClientRect();
  const box = arenaRect(latestData);
  const localX = event.clientX - arenaRectBox.left;
  const localY = event.clientY - arenaRectBox.top;
  const screenX = clamp01((localX - box.screenLeft) / Math.max(1, box.screenWidth));
  const screenY = clamp01((localY - box.screenTop) / Math.max(1, box.screenHeight));
  const ax = clamp01((localX - box.left) / Math.max(1, box.width));
  const ay = clamp01((localY - box.top) / Math.max(1, box.height));
  const col = Math.min(6, Math.max(1, Math.floor(ax * 6) + 1));
  const rowIdx = Math.min(7, Math.max(0, Math.floor(ay * 8)));
  return {screenX, screenY, ax, ay, grid: "ABCDEFGH"[rowIdx] + col};
}

const arenaEl = byId("arena");
arenaEl.addEventListener("pointermove", event => {
  const {screenX, screenY, ax, ay, grid} = coordsFromEvent(event);
  latestPointer = {zone: grid, x: Number(ax.toFixed(4)), y: Number(ay.toFixed(4))};
  const readout = byId("pointer-readout");
  const hud = byId("hover-target-hud");
  const isTouch = mouseMode === "touch" && latestData?.mode !== "Simulation";
  if (latestData && latestData.mode !== "Simulation") {
    const px = Math.round(screenX * ((latestData.state?.screen_width || 1080) - 1));
    const py = Math.round(screenY * ((latestData.state?.screen_height || 2340) - 1));
    if (readout) readout.textContent = isTouch ? `Touch (${px}, ${py})` : `${grid} · (${px}, ${py})`;
    if (hud) {
      hud.textContent = isTouch ? `Touch (${px}, ${py})` : `${activeCardName()} → ${grid}`;
      hud.hidden = false;
    }
  } else {
    if (readout) readout.textContent = `${grid} · ${activeCardName()}`;
    if (hud) {
      hud.textContent = `${activeCardName()} → ${grid}`;
      hud.hidden = false;
    }
  }
  const now = Date.now();
  if (now - lastPointerSentAt >= 100) {
    lastPointerSentAt = now;
    post("pointer", latestPointer).catch(err => {
      if (byId("error")) byId("error").textContent = err.message;
    });
  }
});

arenaEl.addEventListener("pointerleave", () => {
  const hud = byId("hover-target-hud");
  if (hud) hud.hidden = true;
});

arenaEl.addEventListener("pointerdown", event => {
  if (mouseMode !== "touch" || !latestData || latestData.mode === "Simulation" || !latestData.frame_available) return;
  const {screenX, screenY} = coordsFromEvent(event);
  touchDrag = {x: screenX, y: screenY, clientX: event.clientX, clientY: event.clientY};
  arenaEl.setPointerCapture(event.pointerId);
});

arenaEl.addEventListener("pointerup", async event => {
  if (touchDrag && mouseMode === "touch" && latestData?.mode !== "Simulation") {
    const start = touchDrag;
    touchDrag = null;
    const {screenX, screenY} = coordsFromEvent(event);
    const dist = Math.hypot(event.clientX - start.clientX, event.clientY - start.clientY);
    showTouchRipple(event.clientX, event.clientY);
    byId("error").textContent = "";
    try {
      const payload = dist >= 12
        ? {action: "swipe", x: start.x, y: start.y, x2: screenX, y2: screenY}
        : {action: "tap", x: screenX, y: screenY};
      const res = await post("controller/touch", payload);
      setLifecycle("touch", res.message, res.executed ? "ok" : "wait");
    } catch (error) {
      byId("error").textContent = formatError(error.message);
    }
    return;
  }
  if (mouseMode === "deploy" && (event.target === arenaEl || event.target === byId("capture"))) {
    const {ax, ay, grid} = coordsFromEvent(event);
    const card = activeCardName();
    latestPointer = {zone: grid, x: Number(ax.toFixed(4)), y: Number(ay.toFixed(4))};
    showDeployPointer(card, latestPointer);
    flashArenaTarget(latestPointer);
    setLifecycle("queued", `${card} → ${grid} · Queued`, "wait");
    byId("error").textContent = "";
    try {
      await post("commands", {text: `${card} here`, pointer: latestPointer});
    } catch (error) {
      byId("error").textContent = formatError(error.message);
      setLifecycle("error", `${card} → ${grid} ✗`, "err");
    }
  }
});
arenaEl.addEventListener("pointercancel", () => { touchDrag = null; });

function syncMarkerExpiries(rows) {
  const now = Date.now();
  let nextExpiry = Infinity;
  for (const row of rows) {
    if (!markerExpiry.has(row.command_id)) {
      let expiresAt = now + MARKER_TTL_MS;
      if (row.completed_at != null) {
        const ageMs = Math.max(0, now - row.completed_at * 1000);
        expiresAt = ageMs >= MARKER_TTL_MS ? 0 : now + (MARKER_TTL_MS - ageMs);
      } else if (!markerBootstrapped) {
        expiresAt = 0;
      }
      markerExpiry.set(row.command_id, expiresAt);
      while (markerExpiry.size > 80) markerExpiry.delete(markerExpiry.keys().next().value);
    }
    const exp = markerExpiry.get(row.command_id);
    if (exp > now && exp < nextExpiry) nextExpiry = exp;
  }
  markerBootstrapped = true;
  clearTimeout(markerCleanupTimer);
  if (Number.isFinite(nextExpiry)) {
    markerCleanupTimer = setTimeout(() => { if (latestData) renderMarkers(latestData); }, Math.max(30, nextExpiry - now + 20));
  }
}

const ENEMY_GRACE_MS = 240;
const trackedEnemies = [];
let enemyRafId = 0;
let lastEnemyRafAt = 0;

function clearEnemyTracker() {
  if (enemyRafId) {
    cancelAnimationFrame(enemyRafId);
    enemyRafId = 0;
  }
  trackedEnemies.forEach(tr => tr.element.remove());
  trackedEnemies.length = 0;
}

function applyTrackTransform(tr, box) {
  const w = Math.max(22, tr.w * box.width);
  const h = Math.max(24, tr.h * box.height);
  const x = box.left + tr.x * box.width - w / 2;
  const y = box.top + tr.y * box.height - 2;
  tr.element.style.width = `${w.toFixed(1)}px`;
  tr.element.style.height = `${h.toFixed(1)}px`;
  tr.element.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
  if (tr.labelEl.textContent !== tr.zone) tr.labelEl.textContent = tr.zone;
}

function tickEnemyBoxes(ts) {
  enemyRafId = 0;
  if (!trackedEnemies.length || !latestData) return;
  const dt = lastEnemyRafAt ? Math.min(0.06, Math.max(0.004, (ts - lastEnemyRafAt) / 1000)) : 0.016;
  lastEnemyRafAt = ts;
  const now = Date.now();
  const alpha = 1 - Math.exp(-dt * 20);
  const box = arenaRect(latestData);

  for (let i = trackedEnemies.length - 1; i >= 0; i -= 1) {
    const tr = trackedEnemies[i];
    if (now - tr.lastSeenAt > ENEMY_GRACE_MS) {
      tr.element.remove();
      trackedEnemies.splice(i, 1);
      continue;
    }
    tr.x += (tr.targetX - tr.x) * alpha;
    tr.y += (tr.targetY - tr.y) * alpha;
    tr.w += (tr.targetW - tr.w) * alpha;
    tr.h += (tr.targetH - tr.h) * alpha;
    applyTrackTransform(tr, box);
  }
  if (trackedEnemies.length) {
    enemyRafId = requestAnimationFrame(tickEnemyBoxes);
  } else {
    lastEnemyRafAt = 0;
  }
}

function syncEnemyTracker(enemyEl, threats, box) {
  const now = Date.now();
  const primary = threats && threats.length ? threats[0] : null;

  if (primary) {
    if (trackedEnemies.length) {
      // Strictly keep ONE persistent rectangle tracking the primary enemy smoothly
      while (trackedEnemies.length > 1) {
        trackedEnemies.pop().element.remove();
      }
      const tr = trackedEnemies[0];
      tr.targetX = primary.x;
      tr.targetY = primary.y;
      tr.targetW = primary.w || 0.10;
      tr.targetH = primary.h || 0.11;
      tr.zone = primary.zone;
      tr.lastSeenAt = now;
    } else {
      const el = document.createElement("div");
      el.className = "enemy-box";
      const lbl = document.createElement("span");
      lbl.className = "enemy-box-label";
      lbl.textContent = primary.zone;
      el.append(lbl);
      enemyEl.append(el);
      const tr = {
        element: el,
        labelEl: lbl,
        x: primary.x,
        y: primary.y,
        w: primary.w || 0.10,
        h: primary.h || 0.11,
        targetX: primary.x,
        targetY: primary.y,
        targetW: primary.w || 0.10,
        targetH: primary.h || 0.11,
        zone: primary.zone,
        lastSeenAt: now,
      };
      applyTrackTransform(tr, box);
      trackedEnemies.push(tr);
    }
  }

  for (let i = trackedEnemies.length - 1; i >= 0; i -= 1) {
    if (now - trackedEnemies[i].lastSeenAt > ENEMY_GRACE_MS) {
      trackedEnemies[i].element.remove();
      trackedEnemies.splice(i, 1);
    }
  }

  if (trackedEnemies.length && !enemyRafId) {
    lastEnemyRafAt = 0;
    enemyRafId = requestAnimationFrame(tickEnemyBoxes);
  }
}

function renderMarkers(data) {
  layoutArenaGrid(data);
  const phoneVisible = data.mode !== "Simulation";
  const markersEl = byId("markers");
  const enemyEl = byId("enemy-markers");
  if (phoneVisible && (!data.frame_available || !data.calibration?.arena)) {
    markersEl.replaceChildren();
    clearEnemyTracker();
    enemyEl.replaceChildren();
    return;
  }
  const box = arenaRect(data);
  const threats = data.state?.enemy_threats || [];
  syncEnemyTracker(enemyEl, threats, box);

  const rows = data.history
    .filter(row => row.status === "simulated" || row.status === "success" || row.status === "input_sent")
    .slice(0, 5)
    .reverse();

  syncMarkerExpiries(rows);
  const now = Date.now();
  const activeRows = rows.filter(row => (markerExpiry.get(row.command_id) || 0) > now);
  const markerNodes = activeRows.map(row => {
    const marker = item("div", `${row.card} (${row.position.zone})`, "marker");
    marker.style.left = (box.left + row.position.x * box.width) + "px";
    marker.style.top = (box.top + row.position.y * box.height) + "px";
    return marker;
  });
  if (data.next_command?.position) {
    const nxt = data.next_command;
    const nextPin = item("div", `NEXT: ${nxt.card} (${nxt.position.zone})`, "marker next-marker");
    nextPin.style.left = (box.left + nxt.position.x * box.width) + "px";
    nextPin.style.top = (box.top + nxt.position.y * box.height) + "px";
    markerNodes.push(nextPin);
  }
  markersEl.replaceChildren(...markerNodes);
}

function renderTerritoryState(data) {
  const explicitAnywhere = selectedCard && cardPlacementMode(selectedCard, data) === "anywhere";
  const card = explicitAnywhere ? selectedCard : "Knight";
  document.querySelectorAll("#arena-grid .grid-cell").forEach(cell => {
    const access = cellAccessState(Number(cell.dataset.gx), Number(cell.dataset.gy), card, data);
    cell.classList.toggle("pocket-unlocked", access === "pocket");
    cell.classList.toggle("locked-zone", access === "locked");
    const rowLetter = cell.dataset.label?.[0];
    const ghostMatch = Boolean(
      voiceGhostState.zone ? cell.dataset.label === voiceGhostState.zone
        : voiceGhostState.rowLetter ? rowLetter === voiceGhostState.rowLetter : false
    );
    cell.classList.toggle("voice-ghost-cell", ghostMatch);
  });
}

function renderVoiceGhost(data = latestData) {
  const band = byId("voice-ghost-band");
  const reticle = byId("voice-ghost-reticle");
  if (!band || !reticle) return;
  const active = voiceGhostState.updatedAt && (Date.now() - voiceGhostState.updatedAt < 2500);
  if (!active || (!voiceGhostState.rowIdx && voiceGhostState.rowIdx !== 0 && !voiceGhostState.card)) {
    band.hidden = true;
    reticle.hidden = true;
    return;
  }
  const box = arenaRect(data);
  if (!box.width || !box.height) {
    band.hidden = true;
    reticle.hidden = true;
    return;
  }
  if (voiceGhostState.rowIdx != null && voiceGhostState.colIdx == null) {
    band.style.left = box.left + "px";
    band.style.top = (box.top + (voiceGhostState.rowIdx / 8) * box.height) + "px";
    band.style.width = box.width + "px";
    band.style.height = (box.height / 8) + "px";
    band.hidden = false;
  } else {
    band.hidden = true;
  }

  let rx = null;
  let ry = null;
  let targetTag = "";
  if (voiceGhostState.x != null && voiceGhostState.y != null) {
    rx = voiceGhostState.x;
    ry = voiceGhostState.y;
    targetTag = voiceGhostState.zone || (voiceGhostState.rowLetter ? `${voiceGhostState.rowLetter}?` : "Target");
  } else if (voiceGhostState.rowIdx != null) {
    rx = voiceGhostState.colIdx != null ? (voiceGhostState.colIdx - 0.5) / 6 : 0.5;
    ry = (voiceGhostState.rowIdx + 0.5) / 8;
    targetTag = voiceGhostState.zone || `${voiceGhostState.rowLetter}?`;
  } else if (voiceGhostState.card && data?.state?.enemy_threats?.length) {
    const t = data.state.enemy_threats[0];
    rx = t.x;
    ry = t.y;
    targetTag = `Auto-Aim ${t.zone}`;
  }

  if (rx == null || ry == null) {
    reticle.hidden = true;
    return;
  }
  reticle.style.left = (box.left + rx * box.width) + "px";
  reticle.style.top = (box.top + ry * box.height) + "px";
  const prefix = voiceGhostState.card ? `${voiceGhostState.card} → ` : "";
  reticle.querySelector("span").textContent = `${prefix}${targetTag}`;
  reticle.hidden = false;
}
