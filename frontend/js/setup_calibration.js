/** Device auto-discovery, live reconnect helpers, AI tactical actions, and catalog init. */
async function refreshDevices() {
  deviceActionError = "";
  const response = await fetch("/api/devices");
  if (!response.ok) throw new Error("Could not list devices.");
  const {adb, adb_issue, microphones} = await response.json();
  const selection = byId("device")?.value || selectedPhone;
  const ready = adb.filter(device => device.status === "device");

  const devSelect = byId("device");
  if (devSelect) {
    devSelect.replaceChildren(
      new Option("Select Android device", ""),
      ...ready.map(d => new Option(d.model ? `${d.model} (${d.serial})` : d.serial, d.serial))
    );
    if (ready.some(d => d.serial === selection)) devSelect.value = selection;
    else if (ready.length === 1) devSelect.value = ready[0].serial;
  }

  const micSelect = byId("mic");
  const curMic = micSelect?.value;
  if (micSelect) {
    micSelect.replaceChildren(
      new Option("Default microphone", ""),
      ...microphones.map(d => new Option(d.name, d.id))
    );
    if ([...micSelect.options].some(o => o.value === curMic)) micSelect.value = curMic;
  }

  currentDeviceMessage = adb_issue || (ready.length ? `${ready[0].model || ready[0].serial} ready.` : "Connect SM A266B via USB.");
  if (byId("devices-status")) byId("devices-status").textContent = currentDeviceMessage;
}

async function reconnectPhone(mode = "Live") {
  await refreshDevices();
  const serial = byId("device")?.value || selectedPhone;
  if (!serial) throw new Error("No ADB phone detected over USB.");
  return post("controller/connect", {serial, mode});
}

if (byId("reconnect-btn")) byId("reconnect-btn").onclick = handle(() => reconnectPhone("Live"));
if (byId("feed-reconnect")) byId("feed-reconnect").onclick = handle(() => reconnectPhone("Live"));
if (byId("dry-toggle-btn")) {
  byId("dry-toggle-btn").onclick = handle(async () => {
    const nextMode = latestData?.mode === "Dry Run" ? "Live" : "Dry Run";
    if (latestData?.mode === "Simulation") return reconnectPhone(nextMode);
    return post("mode", {mode: nextMode});
  });
}

byId("ai-play-btn").onclick = handle(async () => {
  const res = await post("ai/execute");
  if (res.commands?.length) {
    const first = res.commands[0];
    flashArenaTarget(first.position);
    showDeployPointer(first.card, first.position);
    setLifecycle("queued", `${first.card} → ${first.position.zone} · AI queued`, "wait");
  }
});

byId("ai-auto-btn").onclick = handle(() => post("ai/auto", {enabled: !latestData?.auto_counter}));

refreshDevices().catch(err => {
  if (byId("devices-status")) byId("devices-status").textContent = err.message;
});

fetch("/api/cards").then(r => r.json()).then(cards => {
  cardsCatalog = cards || {};
  if (latestData) renderTerritoryState(latestData);
}).catch(err => {
  if (byId("error")) byId("error").textContent = err.message;
});
