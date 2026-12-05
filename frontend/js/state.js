/** Shared client state, DOM utilities, territory helpers, and API fetch wrappers. */
const byId = id => document.getElementById(id);
const ms = value => value == null ? "—" : value.toFixed(1) + " ms";
const clamp01 = v => Math.min(1, Math.max(0, v));

const MARKER_TTL_MS = 3500;
const CLAUSE_SPLIT_RE = /,\s*(?:then\b)?|\b(?:and then|then|and)\b/i;

let latestEvent = 0;
let latestData = null;
let selectedPhone = null;
let selectedCard = null;
let mouseMode = "deploy";
let viewSchematic = false;
let latestPointer = null;
let lastPointerSentAt = 0;
let touchDrag = null;
let calibrationFrame = null;
let dragStart = null;
let pendingBounds = null;
let currentDeviceMessage = "";
let deviceActionError = "";
let previewRetryAt = 0;
let historyExpanded = false;
let eventFilter = "all";
let storedEvents = [];
let lastAnimatedCmdId = null;
let spacePttActive = false;
let savedMacros = {};
let cardsCatalog = {};
const markerExpiry = new Map();
let markerBootstrapped = false;
let markerCleanupTimer = null;
const voiceGhostState = { card: null, rowIdx: null, rowLetter: null, colIdx: null, zone: null, x: null, y: null, updatedAt: 0 };
let voiceGhostTimer = null;

function safeStorageGet(key) {
  try {
    return sessionStorage.getItem(key);
  } catch (err) {
    return null;
  }
}

function safeStorageSet(key, value) {
  try {
    sessionStorage.setItem(key, value);
  } catch (err) {
    return false;
  }
  return true;
}

async function api(method, path, body) {
  const response = await fetch("/api/" + path, {
    method,
    headers: body === undefined ? undefined : {"Content-Type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Invalid request.");
  return data;
}
const post = (path, body) => api("POST", path, body);
const del = path => api("DELETE", path);

function handle(action, errorTarget = "error") {
  return async event => {
    if (event) event.preventDefault();
    const errEl = byId(errorTarget);
    if (errEl) errEl.textContent = "";
    try {
      await action();
    } catch (error) {
      if (errEl) errEl.textContent = formatError(error.message);
    }
  };
}

function item(tag, text, style) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (style) node.className = style;
  return node;
}

function formatError(msg) {
  if (!msg) return "";
  if (msg.includes("not currently in your hand") && latestData?.state?.hand) {
    const names = latestData.state.hand.map(c => c.card).filter(Boolean);
    if (names.length) return `${msg} Hand: ${names.join(", ")}.`;
  }
  return msg;
}

function activeCardName() {
  if (selectedCard) return selectedCard;
  const hand = latestData?.state?.hand || [];
  const firstKnown = hand.find(c => c.card);
  return firstKnown ? firstKnown.card : "Valkyrie";
}

function modeShortTag(mode) {
  if (mode === "Live") return "LIVE";
  if (mode === "Dry Run") return "DRY";
  return "SIM";
}

function cardPlacementMode(cardName, data = latestData) {
  const rules = data?.territory_rules;
  const anywhereTroops = rules?.anywhere_troops || ["Miner"];
  const territorySpells = rules?.territory_spells || ["The Log", "Barbarian Barrel"];
  if (anywhereTroops.includes(cardName)) return "anywhere";
  const details = cardsCatalog[cardName];
  if (details?.type === "spell" && !territorySpells.includes(cardName)) return "anywhere";
  return "territory";
}

function cellAccessState(x, y, cardName, data = latestData) {
  if (cardPlacementMode(cardName, data) === "anywhere") return "allowed";
  if (y >= 0.5) return "allowed";
  const minY = data?.territory_rules?.pocket_min_y ?? 0.25;
  if (y < minY) return "locked";
  const st = data?.state;
  const open = x < 0.5 ? Boolean(st?.enemy_left_destroyed) : Boolean(st?.enemy_right_destroyed);
  return open ? "pocket" : "locked";
}

function setStatusChip(dotId, textId, color, label) {
  byId(dotId).className = `dot ${color}`;
  byId(textId).textContent = label;
}

function setSegPair(activeBtn, inactiveBtn) {
  activeBtn.classList.add("active");
  activeBtn.setAttribute("aria-pressed", "true");
  inactiveBtn.classList.remove("active");
  inactiveBtn.setAttribute("aria-pressed", "false");
}

function announce(message) {
  const region = byId("sr-status");
  if (region && message) region.textContent = message;
}
