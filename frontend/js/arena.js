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

byId("toggle-grid").onclick = () => {
  const grid = byId("arena-grid");
  const btn = byId("toggle-grid");
  grid.hidden = !grid.hidden;
  btn.classList.toggle("active", !grid.hidden);
  btn.setAttribute("aria-pressed", String(!grid.hidden));
  if (latestData) layoutArenaGrid(latestData);
};

byId("mouse-deploy-btn").onclick = () => {
  mouseMode = "deploy";
  setSegPair(byId("mouse-deploy-btn"), byId("mouse-touch-btn"));
  byId("arena").classList.remove("touch-active");
};
byId("mouse-touch-btn").onclick = () => {
  mouseMode = "touch";
  setSegPair(byId("mouse-touch-btn"), byId("mouse-deploy-btn"));
  byId("arena").classList.toggle("touch-active", latestData?.mode !== "Simulation");
};

byId("expand-screen").onclick = () => {
  const main = byId("workspace-main");
  const btn = byId("expand-screen");
  const expanded = main.classList.toggle("expanded-screen");
  btn.textContent = expanded ? "Compact" : "Expand";
  btn.classList.toggle("active", expanded);
  btn.setAttribute("aria-pressed", String(expanded));
  requestAnimationFrame(() => { if (latestData) renderMarkers(latestData); });
};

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
    readout.textContent = isTouch ? `Touch (${px}, ${py})` : `${grid} · (${px}, ${py})`;
    if (hud) {
      hud.textContent = isTouch ? `Touch (${px}, ${py})` : `${activeCardName()} → ${grid}`;
      hud.hidden = false;
    }
  } else {
    readout.textContent = `${grid} · ${activeCardName()}`;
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

function renderMarkers(data) {
  layoutArenaGrid(data);
  const phoneVisible = data.mode !== "Simulation";
  const markersEl = byId("markers");
  const enemyEl = byId("enemy-markers");
  if (phoneVisible && (!data.frame_available || !data.calibration?.arena)) {
    markersEl.replaceChildren();
    enemyEl.replaceChildren();
    return;
  }
  const box = arenaRect(data);
  const threats = data.state?.enemy_threats || [];
  enemyEl.replaceChildren(...threats.map(t => {
    const marker = item("div", `Enemy ${t.zone}`, "marker enemy-threat");
    marker.style.left = (box.left + t.x * box.width) + "px";
    marker.style.top = (box.top + t.y * box.height) + "px";
    return marker;
  }));

  const rows = data.history
    .filter(row => row.status === "simulated" || row.status === "success" || row.status === "input_sent")
    .slice(0, 5)
    .reverse();

  syncMarkerExpiries(rows);
  const now = Date.now();
  const activeRows = rows.filter(row => (markerExpiry.get(row.command_id) || 0) > now);
  markersEl.replaceChildren(...activeRows.map(row => {
    const marker = item("div", `${row.card} (${row.position.zone})`, "marker");
    marker.style.left = (box.left + row.position.x * box.width) + "px";
    marker.style.top = (box.top + row.position.y * box.height) + "px";
    return marker;
  }));
}

function renderTerritoryState(data) {
  const card = activeCardName();
  document.querySelectorAll("#arena-grid .grid-cell").forEach(cell => {
    const access = cellAccessState(Number(cell.dataset.gx), Number(cell.dataset.gy), card, data);
    cell.classList.toggle("pocket-unlocked", access === "pocket");
    cell.classList.toggle("locked-zone", access === "locked");
  });
}
