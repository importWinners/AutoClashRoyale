/** Command composer, voice push-to-talk controls, quick plays, and history controls. */
function setLifecycle(stage, text, tone = "") {
  const chip = byId("lifecycle-chip");
  if (!chip) return;
  chip.textContent = text || "Idle";
  chip.className = "lifecycle-chip" + (tone ? " " + tone : "");
}

function addRecentPreset(cmdText) {
  const row = byId("presets-row");
  if (!row || [...row.querySelectorAll(".preset")].some(b => b.dataset.cmd === cmdText)) return;
  const btn = item("button", cmdText, "preset");
  btn.type = "button";
  btn.dataset.cmd = cmdText;
  btn.onclick = handle(() => submitCommandText(cmdText));
  row.prepend(btn);
  while (row.children.length > 4) row.lastChild.remove();
}

async function submitCommandText(text) {
  const trimmed = text.trim();
  if (!trimmed) return;
  byId("error").textContent = "";
  const tEl = byId("transcript");
  tEl.textContent = `"${trimmed}"`;
  tEl.classList.remove("partial");
  byId("asr-conf-pill").hidden = true;
  setLifecycle("parsed", "Parsed → Sending", "");
  const res = await post("commands", {text: trimmed, pointer: latestPointer});
  if (res.commands?.length) {
    const first = res.commands[0];
    setLifecycle("queued", `${first.card} → ${first.position.zone} · Queued`, "wait");
    flashArenaTarget(first.position);
    showDeployPointer(first.card, first.position);
    if (res.commands.length === 1 && !trimmed.toLowerCase().includes("here")) {
      addRecentPreset(`${first.card} ${first.position.zone}`);
    }
  }
}

byId("command").onsubmit = handle(async () => {
  const text = byId("text").value;
  await submitCommandText(text);
  byId("text").value = "";
});

byId("cancel-next-btn").onclick = handle(() => submitCommandText("Cancel the next command"));

function initDefaultRecent() {
  ["Knight E3", "Fireball B5"].forEach(cmd => addRecentPreset(cmd));
}
initDefaultRecent();

function renderSavedMacros(macrosMap) {
  savedMacros = macrosMap || {};
  const chipRow = byId("macros-row");
  if (!chipRow) return;
  const entries = Object.entries(savedMacros).sort((a, b) => a[0].localeCompare(b[0]));
  chipRow.replaceChildren(...entries.map(([name, exp]) => {
    const btn = item("button", name, "preset macro-chip");
    btn.type = "button";
    btn.title = `Macro: ${exp}`;
    btn.onclick = handle(() => submitCommandText(name));
    return btn;
  }));
}

async function fetchMacros() {
  const res = await fetch("/api/macros");
  if (res.ok) renderSavedMacros(await res.json());
}
fetchMacros().catch(err => {
  if (byId("error")) byId("error").textContent = err.message;
});

byId("audio-settings-btn").onclick = () => {
  const pop = byId("audio-settings-pop");
  pop.hidden = !pop.hidden;
  byId("audio-settings-btn").setAttribute("aria-expanded", String(!pop.hidden));
};

byId("tts-toggle").onchange = handle(() => post("tts", {enabled: byId("tts-toggle").checked}));
if (byId("wake-toggle")) {
  byId("wake-toggle").onchange = handle(() => post("listening/noise-filter", {
    noise_gate: true,
    require_wake_word: byId("wake-toggle").checked,
  }));
}

byId("listen-toggle").onclick = handle(async () => {
  if (latestData?.listening) await post("listening/stop");
  else await post("listening/start", {device: byId("mic").value || null, mode: "continuous"});
});

const pttBtn = byId("ptt");
pttBtn.onpointerdown = async event => {
  event.preventDefault();
  pttBtn.classList.add("ptt-active");
  try {
    if (!latestData?.listening) {
      await post("listening/start", {device: byId("mic").value || null, mode: "ptt"});
    }
    await post("listening/push-to-talk", {active: true});
    setLifecycle("heard", "Listening (PTT)…", "");
  } catch (e) { byId("error").textContent = e.message; }
};
const endPtt = () => {
  pttBtn.classList.remove("ptt-active");
  post("listening/push-to-talk", {active: false}).catch(err => {
    if (byId("error")) byId("error").textContent = err.message;
  });
};
pttBtn.onpointerup = endPtt;
pttBtn.onpointerleave = endPtt;
pttBtn.onpointercancel = endPtt;

byId("toggle-history").onclick = () => {
  historyExpanded = !historyExpanded;
  byId("toggle-history").setAttribute("aria-expanded", String(historyExpanded));
  byId("history").hidden = !historyExpanded;
  if (latestData) render(latestData);
};
