/** Command composer and always-on nearby microphone controls. */
let micAutoStarted = false;
let micPausedByUser = false;

function setLifecycle(stage, text, tone = "") {
  const chip = byId("lifecycle-chip");
  if (!chip) return;
  chip.textContent = text || "Idle";
  chip.className = "lifecycle-chip" + (tone ? " " + tone : "");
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
    const isNext = first.action === "next";
    setLifecycle(
      isNext ? "next" : "queued",
      isNext ? `NEXT ${first.card} → ${first.position.zone} · Armed` : `${first.card} → ${first.position.zone} · Queued`,
      "wait"
    );
    flashArenaTarget(first.position);
    showDeployPointer(first.card, first.position);
  }
}

byId("command").onsubmit = handle(async () => {
  const text = byId("text").value;
  await submitCommandText(text);
  byId("text").value = "";
});

async function startContinuousMic() {
  const mic = byId("mic")?.value || null;
  await post("listening/start", {device: mic, mode: "continuous"});
}

byId("listen-toggle").onclick = handle(async () => {
  if (latestData?.listening) {
    micPausedByUser = true;
    await post("listening/stop");
  } else {
    micPausedByUser = false;
    await startContinuousMic();
  }
});

if (byId("mic")) {
  byId("mic").onchange = handle(async () => {
    if (latestData?.listening) {
      await post("listening/stop");
      await new Promise(resolve => setTimeout(resolve, 200));
    }
    if (!micPausedByUser && !latestData?.stopped) {
      await startContinuousMic();
    }
  });
}
