/** Command composer and voice push-to-talk controls. */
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

byId("listen-toggle").onclick = handle(async () => {
  if (latestData?.listening) await post("listening/stop");
  else await post("listening/start", {device: byId("mic").value || null, mode: "continuous"});
});

const pttBtn = byId("ptt");
let pttHeld = false;
pttBtn.onpointerdown = async event => {
  event.preventDefault();
  pttHeld = true;
  pttBtn.classList.add("ptt-active");
  setLifecycle("heard", "Listening (PTT)…", "");
  try {
    if (!latestData?.listening) {
      await post("listening/start", {device: byId("mic").value || null, mode: "ptt", active: true});
      if (!pttHeld) {
        post("listening/push-to-talk", {active: false}).catch(() => {});
      }
      return;
    }
    await post("listening/push-to-talk", {active: true});
  } catch (e) {
    if (!String(e.message || "").includes("PTT mode")) byId("error").textContent = e.message;
  }
};
const endPtt = () => {
  if (!pttHeld) return;
  pttHeld = false;
  pttBtn.classList.remove("ptt-active");
  post("listening/push-to-talk", {active: false}).catch(() => {});
};
pttBtn.onpointerup = endPtt;
pttBtn.onpointerleave = endPtt;
pttBtn.onpointercancel = endPtt;
