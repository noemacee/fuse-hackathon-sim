const get = (id) => document.getElementById(id);
const buttons = [...document.querySelectorAll("[data-mode]")];
const names = {
  ready: "Ready",
  running: "Running",
  pausing: "Pausing…",
  paused: "Paused",
  stopping: "Stopping…",
  loading: "Loading",
  complete: "Complete",
  blocked: "Blocked",
  stopped: "Stopped",
  "observe-only": "Observe only",
  disconnected: "Disconnected",
  calibrating: "Preparing",
};
let updateError = "",
  readVersion = 0,
  pending = false,
  poseViewRevision = null;

async function action(command, options = {}) {
  const isStop = command === "stop";
  if (pending && !isStop) return;
  if (!isStop) pending = true;
  try {
    const response = await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command, ...options }),
    });
    const result = await response.json();
    updateError = result.error || "";
    await tick();
  } catch {
    showHint("Workcell server is unavailable.");
  } finally {
    if (!isStop) pending = false;
  }
}
buttons.forEach((button) =>
  button.addEventListener("click", () =>
    action("mode", { mode: button.dataset.mode }),
  ),
);
get("speed").addEventListener("change", (event) =>
  action("speed", { speed: Number(event.target.value) }),
);
get("run").addEventListener("click", () => action("run"));
get("pause").addEventListener("click", () => action(
  get("pause").dataset.paused === "true" ? "resume" : "pause",
));
get("stop").addEventListener("click", () => action("stop"));

function showHint(message) {
  const hint = get("hint");
  hint.textContent = message;
  hint.hidden = !message;
}

function view(state) {
  const busy = ["running", "pausing", "paused", "stopping", "calibrating", "loading"].includes(state.status);
  const active = ["running", "pausing", "paused"].includes(state.status);
  const canPause = state.mode === "sim" && state.supports_contact;
  const paused = state.status === "paused";
  buttons.forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
    button.disabled = busy;
  });
  get("speed").value = state.speed;
  get("speed").disabled = !canPause;
  get("run").disabled = busy || !state.can_run;
  get("pause").disabled = !canPause || !(paused || state.status === "running");
  get("pause").dataset.paused = String(paused);
  get("pause").textContent = paused ? "Resume" : "Pause";
  get("stop").disabled = !active;
  get("run-state").textContent = names[state.status] || state.status;
  const controls = get("station-controls");
  controls.hidden = !state.control_page;
  if (state.control_page) controls.href = state.control_page;
  else controls.removeAttribute("href");
  for (const role of ["top", "wrist"]) {
    get(role).classList.toggle("rotate-camera", state.mode === "real" && state.camera_rotation_deg === 180);
  }
  const contact = state.last_contact;
  get("contact-detail").hidden = !contact;
  get("contact-detail").textContent = contact
    ? `Contact · ${contact.contact_body.replaceAll("_", " ")} · ${contact.peak_axial_n.toFixed(2)} N axial`
    : "";
  showHint(updateError || (state.status === "stopped" ? "" : state.message) || "");
  renderPose(state.mode === "real" ? state.live_pose : null);
  renderGraph(state);
}

function renderPose(pose) {
  get("pose").hidden = !pose;
  poseViewRevision = pose?.view_revision ?? null;
  showPoseView();
  if (!pose) return;
  get("pose-status").textContent = pose.status;
  get("pose-values").hidden = !pose.joints_deg;
  if (!pose.joints_deg) return;
  get("pose-joints").textContent = pose.joints_deg.map((value, i) => `J${i + 1} ${value.toFixed(1)}°`).join(" · ");
  get("pose-xyz").textContent = pose.tcp_xyz_m.map((value) => value.toFixed(3)).join(", ") + " m";
  get("pose-orientation-label").textContent = pose.tcp_wxyz ? "Estimated orientation · WXYZ" : "Estimated orientation · pitch, yaw";
  get("pose-quat").textContent = pose.tcp_wxyz
    ? pose.tcp_wxyz.map((value) => value.toFixed(3)).join(", ")
    : pose.tcp_pitch_yaw_deg.map((value) => value.toFixed(1) + "°").join(", ");
  const margin = Math.min(...pose.limit_margin_deg);
  const joint = pose.limit_margin_deg.indexOf(margin) + 1;
  get("pose-limit").textContent = margin < 0
    ? `J${joint} · ${Math.abs(margin).toFixed(2)}° outside`
    : `J${joint} · ${margin.toFixed(2)}° inside`;
}

function showPoseView() {
  get("pose-view").hidden = poseViewRevision === null;
  const image = get("pose-image");
  if (poseViewRevision === null) {
    image.removeAttribute("src");
    return;
  }
  const url = "/pose/" + get("pose-angle").value + "?v=" + poseViewRevision;
  if (image.getAttribute("src") !== url) image.setAttribute("src", url);
}

get("pose-angle").addEventListener("change", showPoseView);

const cameras = new EventSource("/stream/cameras");
cameras.onmessage = ({ data }) => {
  const frames = JSON.parse(data);
  for (const role of ["top", "wrist"]) {
    const image = get(role);
    if (frames[role]) image.src = `data:image/jpeg;base64,${frames[role]}`;
    else image.removeAttribute("src");
  }
};
const rehearsalStages = ["locate", "grasp", "align", "mate", "release", "verify"];
const contactStages = ["locate", "grasp", "align", "low_align", "mate", "release", "verify"];
const actions = {
  retry_grasp: "Retry grasp",
  withdraw_and_retry: "Withdraw and retry",
  compose_skill: "Composed recovery",
  rescan: "Rescan",
  stop: "Stop",
};
const failureLabels = {
  empty_grasp: "Empty grasp",
  placement_unverified: "Placement unverified",
  seat_not_verified: "Seating unverified",
  insertion_blocked: "Insertion blocked",
};

function renderGraph(state) {
  const contact = state.mode === "sim" && state.scenario === "contact" && state.supports_contact;
  const brass = state.mode === "sim" && state.scenario === "brass_pickup" && state.supports_contact;
  const stages = brass ? ["locate", "grasp", "verify"] : contact ? contactStages : rehearsalStages;
  const graph = get("graph");
  const height = 20 + 60 * stages.length;
  graph.style.height = `${height}px`;
  graph.querySelector("svg").setAttribute("viewBox", `0 0 500 ${height}`);
  graph.querySelector('[data-wire="normal"]').setAttribute("d", stages.slice(1).map((_, i) =>
    `M118 ${60 * (i + 1)} V${60 * (i + 1) + 18}`,
  ).join(" "));
  get("high-align-label").textContent = contact ? "High alignment" : "Align";
  get("high-align-detail").hidden = !contact;
  const graspDetail = get("grasp-detail");
  const pickup = state.pickup;
  const wristTurn = Math.abs(pickup?.wrist_turn_deg ?? 0).toFixed(1);
  graspDetail.hidden = !(contact || brass);
  graspDetail.textContent = brass ? ({
    approaching: "Approaching the round cap",
    gripping: "Gripping and lifting",
    verified: "Lift verified",
  }[pickup?.status] || "Locate the round cap") : {
    observing: "Reading hex flats",
    approaching: "Approaching with jaws open",
    turning: `Turning wrist ${wristTurn}° to flats`,
    gripping: "Descending to grip",
    verified: `${wristTurn}° turn · grip verified`,
  }[pickup?.status] || "Align to hex flats";
  const alignment = state.alignment;
  get("low-align-detail").textContent = {
    probing: alignment?.offset_mm?.some(Boolean) ? "Retrying bore entry" : "Probing bore",
    unloading: "Contact detected · backing off",
    rechecking: "Reobserving bore and rod",
    searching: alignment?.offset_mm ? `Shifting ${alignment.offset_mm.join(", ")} mm` : "Lateral correction",
    spiraling: `Spiral search · ${(alignment?.axial_n ?? 0).toFixed(2)} N`,
    spiral_entry: "Spiral found the bore",
    engaged: alignment?.entry_travel_mm ? `Spiral entry · ${alignment.entry_travel_mm.toFixed(1)} mm down` : "Bore entered",
    blocked: "Entry blocked",
  }[alignment?.status] || "Force-guided entry";
  const trace = state.recovery;
  const currentTrace = !!trace && state.step === state.recovery_step;
  const source = stages.includes(state.recovery_from)
    ? state.recovery_from
    : "verify";
  const sourceY = 39 + 60 * stages.indexOf(source);
  const phase = state.phase;
  const deciding = phase === "recovery";
  const consulting = deciding && trace?.status === "consulting";
  const active = consulting ? "model" : phase;
  const viaModel = trace?.via === "model";
  const action = trace?.action;
  for (const node of graph.querySelectorAll(".node")) {
    const id = node.dataset.phase;
    const index = stages.indexOf(id);
    if (index >= 0) node.style.setProperty("--row", index);
    if (node.classList.contains("normal-node")) node.hidden = index < 0;
    if (node.classList.contains("branch-node")) node.hidden = brass;
    node.classList.toggle(
      "active",
      id === active || (id === "decision" && deciding && !!action),
    );
    node.classList.toggle(
      "done",
      index !== -1 &&
        (phase === "complete" ||
          index < stages.indexOf(deciding ? source : phase)),
    );
    node.classList.toggle("offline", id === "model" && !state.advisor);
    node.classList.toggle(
      "traced",
      currentTrace &&
        ((id === "model" && viaModel) ||
          id === "recovery" ||
          (id === "decision" && !!action)),
    );
    if (id === active) node.setAttribute("aria-current", "step");
    else node.removeAttribute("aria-current");
  }
  get("failure-wire").setAttribute(
    "d",
    `M200 ${sourceY} C248 ${sourceY} 237 119 278 119`,
  );
  get("retry-wire").setAttribute(
    "d",
    `M369 312 V${height - 18} Q369 ${height - 10} 356 ${height - 10} H24 Q14 ${height - 10} 14 ${height - 21} V${sourceY + 10} Q14 ${sourceY} 36 ${sourceY}`,
  );
  for (const [wire, isActive] of Object.entries({
    failure: !!trace,
    escalate: viaModel,
    model: viaModel && !!action,
    local: !!action && !viaModel,
    retry: !!action && action !== "stop",
  })) {
    get("graph")
      .querySelector(`[data-wire="${wire}"]`)
      .classList.toggle("active", currentTrace && isActive);
  }
  get("recovery-label").textContent = trace
    ? (failureLabels[trace.cause] || "Failure") +
      (trace.attempt > 1 ? ` · ${trace.attempt}` : "")
    : "On failure";
  get("model-node-label").textContent = consulting
    ? "Consulting…"
    : state.advisor || "Off";
  get("model-node-label").title = state.advisor || "";
  const skill = trace?.skill;
  get("decision-label").textContent = actions[action] || "Retry or stop";
  get("decision-label").title = skill?.steps.map((step) => step.replaceAll("_", " ")).join(" → ") || "";
  get("decision-detail").textContent = skill
    ? (trace.seating_verified ? "RGB verified" : skill.name.replaceAll("_", " "))
    : action
    ? viaModel
      ? "AI decision"
      : "Local recovery"
    : "Recovery decision";
  get("recovery-detail").hidden = !trace;
  get("recovery-detail").textContent = trace
    ? [
        currentTrace
          ? state.recovery_step
          : `Last recovery: ${state.recovery_step}`,
        consulting ? `Waiting for ${state.advisor || "the model"}` : trace.reason,
        deciding && { withdrawing: "Withdrawing along the rod axis", rechecking: "Rechecking bore with RGB" }[alignment?.status],
      ]
        .filter(Boolean)
        .join(" · ")
    : "";
}

async function tick() {
  const current = ++readVersion;
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error("State unavailable");
    const state = await response.json();
    if (current === readVersion) view(state);
  } catch {
    if (current !== readVersion) return;
    get("run-state").textContent = "Disconnected";
    for (const id of ["run", "pause", "stop", "speed"]) get(id).disabled = true;
    buttons.forEach((button) => (button.disabled = true));
  }
}
setInterval(tick, 350);
tick();
