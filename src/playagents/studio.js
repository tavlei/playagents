const $ = (id) => document.getElementById(id);
const games = {
  racing: {
    title: "Racing",
    metric: "Mean laps",
    max: 2,
    detail: "128 tracks",
    rate: 19,
    unit: "Cars",
    note: "Steer and control the throttle to stay on the track.",
  },
  pursuit: {
    title: "Pursuit",
    metric: "Time in range",
    max: 1,
    detail: "512 episodes",
    rate: 5,
    unit: "Agents",
    note: "Track the moving beacon. Each tick in the circle counts.",
  },
  formation: {
    title: "Formation",
    metric: "Time in formation",
    max: 1,
    detail: "512 pairs",
    rate: 5,
    unit: "Agents",
    note: "Both agents must stay in their assigned rings at the same time.",
  },
  catch: {
    title: "Catch",
    metric: "Catches",
    max: 81,
    detail: "81 starting positions",
    rate: 5,
    unit: "Agents",
    note: "Move the paddle into the spark’s column before it lands.",
  },
};
const fmt = (g, value) =>
  value == null
    ? "—"
    : games[g].max === 1
      ? (value * 100).toFixed(1) + "%"
      : g === "catch"
        ? String(value)
        : value.toFixed(3);
const count = (n) => n.toLocaleString("en-US");
const fileNames = {
  "drive-ember.json": "Ember drive",
  "drive-marina.json": "Marina drive",
  "drive-ridge.json": "Ridge drive",
  "actor.pt": "PyTorch",
  "actor.onnx": "ONNX",
  "csharp.zip": "C# kit",
  "training.ckpt": "Checkpoint",
  "run.json": "Report",
  "race.html": "Replay",
  "pursuit.html": "Replay",
  "catch.html": "Replay",
  "formation.html": "Replay",
};
let rows = [],
  current,
  other,
  selected = "",
  lastViewed = "",
  pendingId = "",
  polling = false,
  activeRun,
  playing = !matchMedia("(prefers-reduced-motion: reduce)").matches,
  frame = 0,
  last = 0,
  signature = "",
  etag = "",
  busy = false,
  request = 0;
const trackIndex = () => Number($("track").value);
const trace = () => current?.replays?.[trackIndex()];
const limit = () => trace()?.paths[1].length - 1 || 1;
const score = (row) => row?.curve?.at(-1)?.[1];
const label = (r) =>
  r.id === "sample"
    ? "Racing · Sample"
    : games[r.game].title +
      " · " +
      r.algo.toUpperCase() +
      " · " +
      r.seed +
      " / " +
      r.id.slice(0, 5);
function paint() {
  const data = trace(),
    rival = other?.replays?.[trackIndex()];
  $("challenge").hidden = current?.game !== "racing" || !data;
  $("waiting").hidden = !!data;
  $("ghost").hidden = !rival;
  $("tick").max = limit();
  for (const key of ["pause", "step", "tick", "speed"]) $(key).disabled = !data;
  if (!data) {
    context.clearRect(0, 0, 1200, 750);
    $("waiting").textContent =
      current?.status === "training"
        ? "Evaluating the first policy…"
        : "No recorded frames for this run.";
    $("counter").textContent = "—";
    $("laps").textContent = "";
    $("baseline").textContent = "";
    return;
  }
  frame = Math.min(frame, limit());
  const [main, random, match] = renderers[current.game](
    context,
    data,
    rival,
    frame,
  );
  $("laps").textContent = main;
  $("baseline").textContent = random;
  $("ghostScore").textContent = match || "";
  $("tick").value = Math.floor(frame);
  $("counter").textContent = Math.floor(frame) + " / " + limit();
}
function graph(hover = null) {
  const c = $("graph").getContext("2d");
  c.clearRect(0, 0, 820, 290);
  const data = [current, other].filter(Boolean);
  const max = Math.max(1, ...data.map((r) => r.curve.at(-1)?.[0] || 0));
  const ceiling = games[current.game].max;
  const x = (n) => 90 + (n * 703) / max;
  const y = (n) => 233 - (n * 208) / ceiling;
  function labelAt(s, a, b, align) {
    c.font = "21px system-ui";
    c.fillStyle = "#a5b8bf";
    c.textAlign = align;
    c.fillText(s, a, b);
  }
  for (let i = 0; i < 5; i++) {
    let score = (ceiling * i) / 4;
    const p = y(score);
    line(
      c,
      [
        [90, p],
        [793, p],
      ],
      "#304049",
      2,
    );
    labelAt(
      ceiling === 1
        ? i * 25 + "%"
        : ceiling === 81
          ? String(Math.round(score))
          : score.toFixed(1),
      78,
      p + 7,
      "right",
    );
  }
  for (let i = 0; i <= 4; i++) {
    const v = (max * i) / 4;
    labelAt(
      v >= 1000 ? (v / 1000).toFixed(1) + "k" : String(v),
      x(v),
      272,
      i === 0 ? "left" : i === 4 ? "right" : "center",
    );
  }
  const tips = [];
  for (const r of data.slice().reverse()) {
    if (!r.curve.length) continue;
    const pts = r.curve.map(([n, v]) => [x(n), y(v)]),
      color = r === current ? palette.current : palette.other;
    line(c, pts, color, 5);
    disk(c, pts.at(-1), 7, color);
    if (hover != null) {
      const pair = r.curve.reduce((best, p) =>
        Math.abs(x(p[0]) - hover) < Math.abs(x(best[0]) - hover) ? p : best,
      );
      disk(c, [x(pair[0]), y(pair[1])], 10, color, "#101b20");
      tips.push(
        (r === current ? "Selected" : "Other") +
          " · " +
          count(pair[0]) +
          " · " +
          fmt(r.game, pair[1]),
      );
    }
  }
  $("readout").hidden = !tips.length;
  $("readout").textContent = tips.reverse().join(" / ");
}
function refresh() {
  if (pendingId && rows.some((row) => row.id === pendingId)) {
    selected = pendingId;
    pendingId = "";
    frame = 0;
  }
  current = rows.find((r) => r.id === selected) || rows.at(-1);
  if (!current) return;
  selected = current.id;
  activeRun = rows.find((r) => r.status === "training");
  const g = games[current.game];
  const sig = rows.map((r) => r.id + r.status).join() + selected;
  if (sig !== signature) {
    signature = sig;
    const old = lastViewed === selected ? $("compare").value : null;
    lastViewed = selected;
    $("runs").replaceChildren(
      ...rows
        .slice()
        .reverse()
        .map((r) => new Option(label(r), r.id)),
    );
    $("runs").value = selected;
    const options = rows.filter(
      (r) => r !== current && r.game === current.game && r.replays.length,
    );
    $("compare").replaceChildren(
      new Option("None", ""),
      ...options.map((r) => new Option(label(r), r.id)),
    );
    $("compare").disabled = !options.length;
    const fallback = current.parent || "";
    if (old === "") $("compare").value = "";
    else if (options.some((r) => r.id === old)) $("compare").value = old;
    else if (options.some((r) => r.id === fallback))
      $("compare").value = fallback;
    $("track").replaceChildren(
      ...(current.game === "racing"
        ? ["Ember", "Marina", "Ridge"]
        : ["Scenario 1", "Scenario 2", "Scenario 3"]
      ).map((s, i) => new Option(s, String(i))),
    );
    const missing = Math.max(
      1,
      (current.updates || 0) - (current.saved_updates || 0),
    );
    $("extra").value = ["interrupted", "paused", "cancelled"].includes(
      current.status,
    )
      ? Math.min(200, missing)
      : 20;
  }
  other = rows.find(
    (r) => r.id === $("compare").value && r.game === current.game,
  );
  $("jump").hidden = !activeRun || activeRun === current;
  $("start").disabled = busy || !!activeRun;
  $("start").hidden = current === activeRun;
  $("cancel").hidden = current !== activeRun;
  $("hold").hidden = current !== activeRun || current.algo === "bc";
  $("teach").disabled = busy || !!activeRun;
  $("cancel").disabled = $("hold").disabled = busy;
  $("resume").disabled = busy || !!activeRun;
  $("status").dataset.phase = current.status;
  $("status").textContent =
    current.id === "sample"
      ? "Sample"
      : current.status[0].toUpperCase() + current.status.slice(1);
  $("title").textContent = g.title;
  const cloned = current.algo === "bc";
  $("details").textContent = cloned
    ? [
        "Behavior cloning",
        "Seed " + current.seed,
        count(current.examples) + " examples",
        current.epochs + " epochs",
      ].join("  ·  ")
    : [
        current.algo.toUpperCase(),
        "Seed " + current.seed,
        current.envs + " " + g.unit.toLowerCase(),
        current.id === "sample"
          ? "Recorded run"
          : "Run " + current.id.slice(0, 8),
      ].join("  ·  ");
  $("metric").textContent = g.metric;
  $("metricNote").textContent = g.detail;
  $("value").textContent = fmt(current.game, score(current));
  $("delta").textContent = other ? "vs " + fmt(other.game, score(other)) : "";
  const done = current.curve.at(-1)?.[0] || 0,
    goal = cloned
      ? current.examples * current.epochs
      : current.envs * 32 * current.updates;
  $("summary").textContent =
    count(done) + " / " + count(goal) + (cloned ? " examples seen" : " steps");
  $("progress").value = done / goal;
  $("elapsed").textContent = (current.seconds ?? 0).toFixed(2) + " s";
  if (!trace()) $("track").value = 0;
  $("track").disabled = current.replays.length < 2;
  $("note").textContent = cloned
    ? "The agent learned from steering and throttle examples. Test its score on 128 tracks."
    : g.note;
  $("files").replaceChildren();
  const files = current.files || [],
    saved = current.saved_updates;
  const ongoing = current.status === "training";
  if (!ongoing)
    for (const file of files) {
      if (!Object.hasOwn(fileNames, file)) continue;
      const link = document.createElement("a");
      link.textContent = fileNames[file];
      link.href = "/files/" + encodeURIComponent(selected) + "/" + file;
      link.download = selected.slice(0, 8) + "-" + file;
      $("files").append(link);
    }
  $("fileHint").textContent = saved ? "Block " + saved : "";
  if (!$("files").children.length) {
    const p = document.createElement("p");
    p.textContent =
      cloned && ongoing
        ? "Learning from recorded drives…"
        : ongoing
          ? "Checkpoints are saved every four blocks. Pause to download."
          : "Train a new agent to save its files.";
    $("files").append(p);
  }
  const canResume = !ongoing && files.includes("training.ckpt");
  $("extraActions").hidden = !canResume;
  $("from").textContent = canResume && saved ? "From block " + saved : "";
  $("extendHint").textContent = cloned
    ? "Race again to collect another drive for a new model."
    : canResume
      ? "Creates a new run and keeps this one."
      : ongoing
        ? "Pause to keep training state."
        : "Requires a run with a training checkpoint.";
  if (current.error || current.warning)
    message(current.error || current.warning);
  graph();
  paint();
}
function message(text = "") {
  $("msg").textContent = text;
  $("msg").hidden = !text;
}
function choose(id) {
  pendingId = "";
  selected = id;
  frame = 0;
  message();
  refresh();
}
async function poll(force = false) {
  // A slow server may take longer than the refresh interval. Never let a
  // background poll supersede the response that selects a newly created run.
  if (!force && (busy || polling)) return;
  const ticket = ++request;
  polling = true;
  try {
    const r = await fetch("/runs", {
      headers: etag ? { "If-None-Match": etag } : {},
    });
    if (ticket !== request) return;
    if (r.status !== 304) {
      if (!r.ok) throw Error();
      const next = await r.json();
      if (ticket !== request) return;
      rows = next;
      const old = etag;
      etag = r.headers.get("ETag") || "";
      if (old && old.split("-")[0] !== etag.split("-")[0]) {
        location.reload();
        return;
      }
      refresh();
    }
    $("connection").textContent = "Connected";
    $("connection").className = "";
  } catch {
    if (ticket !== request) return;
    $("connection").textContent = "Disconnected";
    $("connection").className = "lost";
  } finally {
    if (ticket === request) polling = false;
  }
}
async function submit(path, body) {
  if (busy) return;
  busy = true;
  message();
  refresh();
  try {
    const res = await fetch(path, {
      method: "POST",
      headers: { "X-Studio": token, "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.status === 403) throw Error("Studio restarted. Reload this page.");
    const reply = await res.json();
    if (!res.ok) throw Error(reply);
    if (reply) pendingId = reply;
    await poll(true);
  } catch (e) {
    message(e.message);
  } finally {
    busy = false;
    refresh();
  }
}
function configure() {
  const game = $("game").value;
  const before = $("algo").value,
    options = game === "racing" ? ["sac"] : ["ppo", "a2c"];
  $("algo").replaceChildren(
    ...options.map((s) => new Option(s.toUpperCase(), s)),
  );
  if (options.includes(before)) $("algo").value = before;
  $("laneLabel").textContent = games[game].unit;
  $("envs").step = game === "formation" ? 2 : 1;
  if (!$("envs").dataset.edited) $("envs").value = game === "racing" ? 64 : 128;
  $("settings").oninput();
}
$("settings").oninput = () => {
  $("estimate").textContent =
    count(+$("updates").value * 32 * +$("envs").value) + " training steps";
};
$("envs").addEventListener("input", () => {
  $("envs").dataset.edited = "1";
});
$("game").onchange = configure;
configure();
$("settings").oninput();
$("settings").onsubmit = (e) => {
  e.preventDefault();
  submit("/train", {
    game: $("game").value,
    algo: $("algo").value,
    seed: +$("seed").value,
    updates: +$("updates").value,
    envs: +$("envs").value,
  });
};
$("extend").onsubmit = (e) => {
  e.preventDefault();
  submit("/extend", { key: selected, updates: +$("extra").value });
};
$("cancel").onclick = () => submit("/cancel", { key: selected });
$("hold").onclick = () => submit("/pause", { key: selected });
$("jump").onclick = () => choose(activeRun.id);
$("runs").onchange = () => choose($("runs").value);
$("compare").onchange = refresh;
$("track").onchange = () => {
  frame = 0;
  paint();
};
$("graph").onpointermove = (e) => {
  if (current)
    graph(
      ((e.clientX - e.target.getBoundingClientRect().left) * 820) /
        e.target.clientWidth,
    );
};
$("graph").onpointerleave = () => {
  if (current) graph();
};
function play(b) {
  playing = b;
  $("pause").setAttribute("aria-label", b ? "Pause playback" : "Play replay");
  $("pause").innerHTML =
    '<svg viewBox="0 0 24 24"><path d="' +
    (b ? "M5 4h5v16H5zM14 4h5v16h-5z" : "M6 4v16l14-8z") +
    '"/></svg>';
}
play(playing);
$("pause").onclick = () => play(!playing);
function skip(n) {
  play(false);
  frame = Math.min(limit(), Math.max(0, Math.floor(frame) + n));
  paint();
}
$("step").onclick = () => skip(1);
$("tick").oninput = (e) => {
  play(false);
  frame = +e.target.value;
  paint();
};
window.onkeydown = (e) => {
  if (
    $("duel").open ||
    e.target.matches("input,button,select,a") ||
    e.ctrlKey ||
    e.metaKey ||
    e.altKey
  )
    return;
  if (e.code === "Space") {
    e.preventDefault();
    play(!playing);
  }
  if (e.code === "ArrowRight" || e.code === "ArrowLeft") {
    e.preventDefault();
    skip(e.code === "ArrowRight" ? 1 : -1);
  }
};
function animate(now) {
  if (playing && !$("duel").open && trace()) {
    const duration = limit() + games[current.game].rate * 0.45;
    const next =
      frame +
      Math.min(now - last, 100) *
        0.001 *
        games[current.game].rate *
        Number($("speed").value);
    frame = next % duration;
    const original = frame;
    paint();
    frame = original;
  }
  last = now;
  requestAnimationFrame(animate);
}
if (embedded) {
  document.body.classList.add("offline");
  $("connection").textContent = "Offline replay";
  rows = [embedded];
  refresh();
} else {
  poll();
  setInterval(poll, 600);
}
requestAnimationFrame(animate);
