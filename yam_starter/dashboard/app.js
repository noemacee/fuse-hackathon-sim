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
  calibrating: "Calibrating",
};
let lastFrame = null,
  updateError = "",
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
    get("hint").textContent = "Workcell server is unavailable.";
  } finally {
    pending = false;
  }
}
buttons.forEach((button) =>
  button.addEventListener("click", () =>
    action("mode", { mode: button.dataset.mode }),
  ),
);
get("profile").addEventListener("change", (event) =>
  action("setup", { profile: event.target.value }),
);
get("sensor").addEventListener("change", (event) =>
  action("setup", { sensor: event.target.value }),
);
get("run").addEventListener("click", () => action("run"));
get("calibrate").addEventListener("click", () => action("calibrate"));
get("stop").addEventListener("click", () => action("stop"));

function view(state) {
  get("connection").classList.remove("off");
  get("connection").lastElementChild.textContent = "Connected";
  buttons.forEach((button) =>
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.mode === state.mode),
    ),
  );
  get("mode-label").textContent =
    state.mode === "sim" ? "MuJoCo / YAM" : "Physical YAM";
  const busy = ["running", "calibrating", "loading"].includes(state.status);
  buttons.forEach((button) => (button.disabled = busy));
  get("profile").value = state.profile;
  get("sensor").value = state.sensor;
  get("profile").disabled = busy || state.mode === "real";
  get("sensor").disabled = busy;
  get("run").disabled = busy || !state.can_run;
  get("calibrate").disabled = busy || state.mode === "real";
  get("stop").disabled = state.status !== "running";
  get("run-state").textContent = names[state.status] || state.status;
  get("active-step").textContent = state.step || "Ready to run";
  get("bar").max = state.steps.length || 19;
  get("bar").value = state.completed;
  get("progress").textContent =
    `${state.completed} of ${state.steps.length || 19} steps verified`;
  get("hint").textContent = updateError || state.message || "";
  get("model-state").textContent = state.advisor
    ? `${state.advisor} after 2 failures`
    : "Recovery model off";
  get("workcell-kind").textContent = state.station_kind;
  get("recovery-label").textContent = state.recovery
    ? state.recovery.action.replaceAll("_", " ")
    : state.advisor
      ? "Consult after repeated failures"
      : "Bounded local retry";
  for (const li of get("graph").children)
    li.classList.toggle("active", li.dataset.phase === state.phase);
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
  const c = state.calibration;
  get("calibration-status").textContent = c
    ? "Fixture registered"
    : "Awaiting measurement";
  get("shift").textContent = c
    ? c.xy_mm.map((value) => value.toFixed(1)).join(", ") + " mm"
    : "—";
  get("yaw").textContent = c ? c.yaw_deg.toFixed(2) + "°" : "—";
  get("fit").textContent = c ? c.rms_mm.toFixed(2) + " mm" : "—";
  get("elapsed").textContent = c ? (c.seconds * 1000).toFixed(0) + " ms" : "—";
  if (lastFrame !== state.frame) {
    for (const role of ["top", "wrist"]) {
      const image = get(role);
      if (state.frame) image.src = `/frame/${role}?v=${state.frame}`;
      else image.removeAttribute("src");
      get(`${role}-state`).textContent = state.frame
        ? state.sensor === "depth"
          ? "RGB + depth input"
          : "RGB input"
        : "Awaiting feed";
    }
    lastFrame = state.frame;
  }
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
