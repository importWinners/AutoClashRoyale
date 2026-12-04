/** Microphone discovery, phone reconnect helper, AI tactical actions, and catalog init. */
async function refreshDevices() {
  deviceActionError = "";
  const response = await fetch("/api/devices");
  if (!response.ok) throw new Error("Could not list devices.");
  const {adb, adb_issue, microphones} = await response.json();
  const ready = adb.filter(device => device.status === "device");
  if (!selectedPhone && ready.length) selectedPhone = ready[0].serial;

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
}

async function reconnectPhone(mode = "Live") {
  await refreshDevices();
  const serial = selectedPhone;
  if (!serial) throw new Error("No ADB phone detected over USB.");
  return post("controller/connect", {serial, mode});
}

if (byId("feed-reconnect")) byId("feed-reconnect").onclick = handle(() => reconnectPhone("Live"));
byId("ai-play-btn").onclick = handle(() => post("ai/execute"));
byId("ai-auto-btn").onclick = handle(async () => {
  await post("ai/auto", {enabled: !latestData?.auto_counter});
});

async function loadCardCatalog() {
  const res = await fetch("/api/cards");
  if (!res.ok) return;
  const catalog = await res.json();
  cardsCatalog = Array.isArray(catalog) ? Object.fromEntries(catalog.map(c => [c.name, c])) : (catalog || {});
  if (latestData) renderTerritoryState(latestData);
}

loadCardCatalog().catch(err => {
  if (byId("error")) byId("error").textContent = err.message;
});
refreshDevices().catch(err => {
  if (byId("error")) byId("error").textContent = err.message;
});
