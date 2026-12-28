// Race a frozen trajectory. Only an explicit training request sends controls to Studio.
(() => {
  const dialog = $("duel"),
    c = $("cockpit").getContext("2d");
  const buttons = [...dialog.querySelectorAll("[data-drive]")];
  const mapped = {
    ArrowLeft: "out",
    KeyA: "out",
    ArrowRight: "in",
    KeyD: "in",
    ArrowDown: "brake",
    KeyS: "brake",
  };
  const keys = new Map(),
    taps = new Set(),
    best = new Map();
  const interval = 125;
  let bestFor;
  let record,
    stage,
    scene,
    actor,
    player,
    path,
    commands,
    off,
    clock,
    lastTime,
    raf;
  const mode = () => dialog.dataset.state;
  const setMode = (state) => {
    dialog.dataset.state = state;
    $("racePanel").hidden = ["countdown", "running"].includes(state);
    $("freeze").hidden = !$("racePanel").hidden;
    $("nextTrack").hidden = state !== "finished" || record.replays.length < 2;
    $("recording").hidden = state !== "finished";
    const canTeach =
      !embedded && state === "finished" && record.status !== "training";
    $("teach").hidden = !canTeach;
    $("pedals").hidden = canTeach;
    $("teach").disabled = busy || !!activeRun;
    for (const b of buttons) b.disabled = $("freeze").hidden;
  };
  function hint(tag, title, detail, button) {
    $("raceTag").textContent = tag;
    $("raceTitle").textContent = title;
    $("raceHint").textContent = detail;
    $("ignite").textContent = button;
    $("ignite").focus({ preventScroll: true });
  }
  function down(name) {
    return taps.has(name) || [...keys.values()].includes(name);
  }
  function light() {
    for (const b of buttons) b.classList.toggle("on", down(b.dataset.drive));
  }
  function clear() {
    keys.clear();
    taps.clear();
    light();
  }
  function hold(id, name) {
    if (!["running", "countdown"].includes(mode())) return;
    keys.set(id, name);
    if (mode() === "running") taps.add(name);
    light();
  }
  function release(id) {
    keys.delete(id);
    light();
  }
  const laps = (distance) => (distance / 128).toFixed(3);
  function draw() {
    if (scene.track !== lastCourse) {
      paintCourse(scene.track);
      lastCourse = scene.track;
    }
    c.drawImage(staticLayer, 0, 0);
    const tick = commands.length;
    const countdown = mode() === "countdown";
    const t =
      mode() === "running" ? Math.max(0, tick - 1 + clock / interval) : tick;
    const pos = mixPath(path, t, (p) => p);
    const ai = mixPath(actor, t, (p) => p);
    const behind = pos[0] - ai[0];
    if (mode() === "running" || countdown) {
      text(
        c,
        countdown ? String(Math.ceil(-clock / 600)) : laps(pos[0]),
        600,
        379,
        countdown ? 92 : 50,
        countdown ? palette.gold : palette.other,
      );
      text(c, countdown ? "GET READY" : "YOUR LAPS", 600, 414, 18, "#d4ebe7");
    }
    if (player.offroad) disk(c, polar(pos), 34, "#ff946b66", palette.random);
    car(c, actor, t, palette.current);
    car(c, path, t, palette.other);
    const [x, y] = polar(pos);
    c.beginPath();
    c.arc(x, y, 26, 0, Math.PI * 2);
    c.strokeStyle = palette.other;
    c.lineWidth = 3;
    c.stroke();
    $("raceClock").textContent =
      (((128 - tick) * interval) / 1000).toFixed(1) + " s";
    $("yourDistance").textContent = laps(pos[0]);
    $("aiDistance").textContent = laps(ai[0]);
    $("roadStatus").textContent = player.offroad
      ? "Off track"
      : down("brake")
        ? "Braking"
        : "Auto throttle";
    $("roadStatus").classList.toggle("warn", player.offroad);
    $("gap").textContent =
      tick === 0
        ? "128 ticks"
        : laps(Math.abs(behind)) +
          " laps " +
          (behind >= 0 ? "ahead" : "behind");
  }
  function discard() {
    const link = $("recording");
    if (link.hasAttribute("href")) URL.revokeObjectURL(link.href);
    link.removeAttribute("href");
  }
  function prepare(index) {
    cancelAnimationFrame(raf);
    discard();
    clear();
    stage = index;
    scene = record.replays[stage];
    actor = scene.paths[1];
    player = drivingState(actor[0][1]);
    path = [actor[0]];
    commands = [];
    off = 0;
    clock = 0;
    setMode("ready");
    $("duelTrack").textContent =
      $("track").options[index].textContent +
      " · " +
      record.algo.toUpperCase() +
      " · Seed " +
      record.seed;
    hint(
      "TIME TRIAL  /  16 SEC",
      "Beat the agent",
      "Drive the blue car. Hold Out or In to steer away from or toward the center. Brake on sharp bends.",
      "Start race",
    );
    draw();
  }
  function finish() {
    clear();
    setMode("finished");
    const target = actor[128][0],
      diff = player.progress - target;
    if (!best.has(stage) || player.progress > best.get(stage).distance) {
      best.set(stage, { distance: player.progress, actions: commands });
    }
    const high = best.get(stage).distance;
    $("teach").textContent =
      best.size === 1
        ? "Train on my best drive"
        : "Train on " + best.size + " best drives";
    $("teach").title =
      "Use the farthest drive from each track in this session.";
    hint(
      "FINISH  /  " + laps(high) + " BEST",
      Math.abs(diff) < 0.00001
        ? "Dead heat"
        : diff > 0
          ? "You won"
          : "Agent won",
      "You drove " +
        laps(player.progress) +
        " laps. The agent drove " +
        laps(target) +
        ". Off track for " +
        off +
        " of 128 ticks.",
      "Race again",
    );
    const demo = {
      format: "playagents.racing.v1",
      track: scene.track,
      initial_radius: path[0][1],
      actions: commands,
    };
    const blob = new Blob([JSON.stringify(demo)], { type: "application/json" });
    $("recording").href = URL.createObjectURL(blob);
    $("recording").download =
      "drive-" + $("track").options[stage].textContent.toLowerCase() + ".json";
  }
  function advance(now) {
    if (!dialog.open || !["running", "countdown"].includes(mode())) return;
    clock += Math.min(now - lastTime, 200);
    lastTime = now;
    if (mode() === "countdown" && clock >= 0) setMode("running");
    while (clock >= interval && commands.length < 128) {
      clock -= interval;
      const action = [
        Number(down("out")) - Number(down("in")),
        down("brake") ? -1 : 1,
      ];
      taps.clear();
      light();
      player = driveTick(scene.track, player, ...action);
      commands.push(action);
      path.push([player.progress, player.radius]);
      if (player.offroad) off++;
    }
    if (commands.length === 128) finish();
    draw();
    if (mode() !== "finished") raf = requestAnimationFrame(advance);
  }
  function start() {
    if (mode() === "finished") prepare(stage);
    const resume = mode() === "paused";
    setMode("countdown");
    $("freeze").focus({ preventScroll: true });
    clock = resume ? -600 : -1800;
    lastTime = performance.now();
    draw();
    raf = requestAnimationFrame(advance);
  }
  function freeze() {
    if (!dialog.open || !["running", "countdown"].includes(mode())) return;
    cancelAnimationFrame(raf);
    clear();
    setMode("paused");
    hint(
      "PAUSED",
      "Race on hold",
      "Resume from tick " + commands.length + " of 128.",
      "Resume",
    );
    draw();
  }
  $("challenge").onclick = () => {
    record = current;
    if (bestFor !== record.id) {
      best.clear();
      bestFor = record.id;
    }
    dialog.showModal();
    prepare(trackIndex());
  };
  $("teach").onclick = () => {
    if (embedded || busy || activeRun || !best.size || mode() !== "finished")
      return;
    const payload = {
      key: record.id,
      drives: [...best].map(([index, d]) => ({ index, actions: d.actions })),
    };
    dialog.close();
    submit("/imitate", payload);
  };
  $("ignite").onclick = start;
  $("freeze").onclick = freeze;
  $("nextTrack").onclick = () => prepare((stage + 1) % record.replays.length);
  $("leave").onclick = () => dialog.close();
  dialog.onclose = () => {
    cancelAnimationFrame(raf);
    discard();
    clear();
    record = null;
    paint();
  };
  window.addEventListener("keydown", (e) => {
    if (!dialog.open) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code in mapped) {
      e.preventDefault();
      if (!e.repeat) hold(e.code, mapped[e.code]);
    } else if (
      e.code === "KeyP" ||
      (e.code === "Space" && $("racePanel").hidden)
    ) {
      e.preventDefault();
      if (!e.repeat) {
        if (mode() === "paused") start();
        else freeze();
      }
    }
  });
  window.addEventListener("keyup", (e) => {
    if (dialog.open) release(e.code);
  });
  window.addEventListener("blur", freeze);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) freeze();
  });
  for (const b of buttons) {
    b.onpointerdown = (e) => {
      e.preventDefault();
      b.setPointerCapture(e.pointerId);
      hold(e.pointerId, b.dataset.drive);
    };
    b.onlostpointercapture =
      b.onpointercancel =
      b.onpointerup =
        (e) => release(e.pointerId);
    b.oncontextmenu = (e) => e.preventDefault();
  }
})();
