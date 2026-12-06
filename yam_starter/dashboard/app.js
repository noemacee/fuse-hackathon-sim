const get = (id) => document.getElementById(id);
const buttons = [...document.querySelectorAll("[data-mode]")];
const names = {
  ready: "Ready",
  running: "Running",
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
  pending = false;

async function action(command, options = {}) {
  if (pending) return;
  pending = true;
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
    pending = false;
  }
}
buttons.forEach((button) =>
  button.addEventListener("click", () =>
    action("mode", { mode: button.dataset.mode }),
  ),
);
get("sensor").addEventListener("change", (event) =>
  action("setup", { sensor: event.target.value }),
);
get("scenario").addEventListener("change", (event) =>
  action("setup", { scenario: event.target.value }),
);
get("contact-test").addEventListener("change", (event) =>
  action("contact_test", { contact_test: event.target.value }),
);
get("speed").addEventListener("change", (event) =>
  action("speed", { speed: Number(event.target.value) }),
);
get("run").addEventListener("click", () => action("run"));
get("stop").addEventListener("click", () => action("stop"));

function showHint(message) {
  const hint = get("hint");
  hint.textContent = message;
  hint.hidden = !message;
}

function view(state) {
  get("connection").classList.remove("off");
  get("connection").lastElementChild.textContent = "Connected";
  buttons.forEach((button) =>
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.mode === state.mode),
    ),
  );
  const busy = ["running", "calibrating", "loading"].includes(state.status);
  buttons.forEach((button) => (button.disabled = busy));
  get("sensor").value = state.sensor;
  get("scenario").value = state.scenario || "assembly";
  get("scenario").hidden = state.mode === "real" || !state.supports_contact;
  get("scenario").disabled = busy;
  get("contact-test").hidden = get("scenario").hidden || state.scenario !== "contact";
  get("contact-test").disabled = busy;
  get("contact-test").value = state.contact_test;
  get("speed").hidden = get("scenario").hidden;
  get("speed").value = state.speed;
  get("run").firstChild.textContent =
    state.scenario === "contact" && state.mode === "sim"
      ? "Run contact trial "
      : state.mode === "sim" && state.supports_contact
        ? "Run rehearsal "
        : "Run assembly ";
  const contact = state.last_contact;
  get("contact-detail").hidden = !contact;
  get("contact-detail").textContent = contact
    ? `Contact · ${contact.contact_body.replaceAll("_", " ")} · ${contact.peak_axial_n.toFixed(2)} N axial`
    : "";
  get("sensor").disabled = busy;
  get("run").disabled = busy || !state.can_run;
  get("stop").disabled = state.status !== "running";
  get("run-state").textContent = names[state.status] || state.status;
  get("active-step").textContent = state.step || "Ready to run";
  get("bar").max = state.steps.length || 19;
  get("bar").value = state.completed;
  get("progress").textContent =
    `${state.completed} of ${state.steps.length || 19} steps verified`;
  showHint(updateError || state.message || "");
  get("workcell-kind").textContent = state.station_kind;
  renderGraph(state);
  const key = state.steps.join("|") + ";" + state.completed + ";" + state.step;
  if (key !== get("ledger").dataset.key) {
    const rows = state.steps.map((name, i) => {
      const li = document.createElement("li");
      const n = document.createElement("b"),
        title = document.createElement("span"),
        status = document.createElement("i");
      n.textContent = String(i + 1).padStart(2, "0");
      title.textContent = name;
      if (i < state.completed) {
        li.className = "done";
        status.textContent = "Verified";
      } else if (name === state.step) {
        li.className = "current";
        status.textContent = "Current";
      }
      li.append(n, title, status);
      return li;
    });
    get("ledger").replaceChildren(...rows);
    get("ledger").dataset.key = key;
    get("ledger")
      .querySelector(".current")
      ?.scrollIntoView({ block: "nearest" });
  }
  for (const role of ["top", "wrist"]) {
    get(`${role}-state`).textContent = state.frame
      ? state.sensor === "depth"
        ? "RGB + depth input"
        : "RGB input"
      : "Awaiting feed";
  }
}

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
  const stages = contact ? contactStages : rehearsalStages;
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
  graspDetail.hidden = !contact;
  graspDetail.textContent = {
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
    if (id === "low_align") node.hidden = !contact;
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
    const state = await response.json();
    if (current === readVersion) view(state);
  } catch {
    get("connection").classList.add("off");
    get("connection").lastElementChild.textContent = "Disconnected";
  }
}
setInterval(tick, 350);
tick();
