// Rendering is a pure read of recorded evaluation steps. Never advance the game here.
const palette = {
  current: "#c7f76a",
  other: "#72d1ff",
  random: "#ff946b",
  gold: "#ffdc58",
};
const arena = document.getElementById("arena");
const context = arena.getContext("2d");
const staticLayer = document.createElement("canvas");
staticLayer.width = arena.width;
staticLayer.height = arena.height;
let lastCourse = null;

function line(c, points, color, width, dash = []) {
  if (!points.length) return;
  c.beginPath();
  points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.lineWidth = width;
  c.strokeStyle = color;
  c.lineJoin = "round";
  c.setLineDash(dash);
  c.stroke();
  c.setLineDash([]);
}
function disk(c, [x, y], r, color, outline) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fillStyle = color;
  c.fill();
  if (outline) {
    c.lineWidth = 3;
    c.strokeStyle = outline;
    c.stroke();
  }
}
function text(c, s, x, y, size, color) {
  c.fillStyle = color;
  c.textAlign = "center";
  c.font = "600 " + size + "px system-ui,sans-serif";
  c.fillText(s, x, y);
}
function polar([p, r]) {
  const angle = (p * Math.PI) / 64;
  return [600 + Math.cos(angle) * r * 330, 375 + Math.sin(angle) * r * 330];
}
function paintCourse(track) {
  const c = staticLayer.getContext("2d");
  c.fillStyle = "#153532";
  c.fillRect(0, 0, 1200, 750);
  let state = 523;
  const random = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  for (let i = 0; i < 32; i++) {
    const x = i * 78 - 800;
    line(
      c,
      [
        [x, 0],
        [x + 600, 750],
      ],
      "#193b36",
      39,
    );
  }
  // Water, embankment and trees stay outside the maximum road radius.
  const water = [
    [0, 590],
    [85, 630],
    [170, 625],
    [215, 664],
    [240, 760],
    [0, 760],
  ];
  c.beginPath();
  water.forEach(([x, y]) => c.lineTo(x, y));
  c.closePath();
  c.lineWidth = 18;
  c.strokeStyle = "#34605c";
  c.stroke();
  c.fillStyle = "#17495b";
  c.fill();
  for (let i = 0; i < 65; i++) {
    const x = random() * 165,
      y = 674 + random() * 80;
    line(
      c,
      [
        [x, y],
        [x + 15, y],
      ],
      "#2e6772",
      2,
    );
  }
  for (let i = 0; i < 760; i++) {
    const x = random() * 1210,
      y = random() * 760,
      radius = Math.hypot(x - 600, y - 375);
    if (radius < 370 || (y > 565 && x < 280) || (x > 920 && y > 210 && y < 535))
      continue;
    const r = 5 + random() * 13;
    disk(c, [x + 3, y + 6], r + 2, "#0b242680");
    disk(c, [x, y], r, ["#255047", "#336451", "#245a45"][i % 3]);
    disk(c, [x - r * 0.15, y - r * 0.25], r * 0.68, "#477d543f");
  }
  for (let i = 0; i < 3; i++) {
    const y = 218 + i * 110;
    c.fillStyle = "#0f292a";
    c.fillRect(1013, y + 9, 63, 106);
    c.fillStyle = "#425457";
    c.fillRect(1004, y, 63, 105);
    c.fillStyle = "#91a8a2";
    c.fillRect(1004, y, 9, 105);
    for (let j = 0; j < 140; j++) {
      c.fillStyle = ["#efcf8d", "#e37d5e", "#6a8bba", "#324b57"][j % 4];
      c.fillRect(1016 + random() * 45, y + 3 + random() * 96, 4, 4);
    }
  }
  const ring = (offset) =>
    [...track, track[0]].map((r, i) => polar([i, r + offset]));
  const fill = (width, color) => {
    const pts = [...ring(width), ...ring(-width).reverse()];
    c.beginPath();
    pts.forEach(([x, y]) => c.lineTo(x, y));
    c.closePath();
    c.fillStyle = color;
    c.fill();
  };
  fill(0.157, "#0c2225");
  fill(0.146, "#68716a");
  fill(0.13, "#333c42");
  for (const sign of [-1, 1]) {
    const rim = ring(0.121 * sign);
    line(c, rim, "#f1eae0", 8);
    line(c, rim, "#e46148", 8, [14, 14]);
    line(c, ring(0.103 * sign), "#8da19e", 1.5);
  }
  const path = ring(0);
  line(c, path, "#252d335e", 38);
  line(c, path, "#9baba9a6", 2, [12, 14]);
  c.save();
  c.translate(...path[0]);
  for (let i = 0; i < 10; i++)
    for (let j = 0; j < 2; j++) {
      c.fillStyle = (i + j) % 2 ? "#182025" : "#e2e6de";
      c.fillRect((i - 5) * 7, j * 7 - 7, 7, 7);
    }
  c.restore();
}
function mixPath(path, t, position) {
  const i = Math.floor(t),
    a = position(path[i]),
    b = position(path[Math.min(path.length - 1, i + 1)]);
  return a.map((v, k) => v + (b[k] - v) * (t - i));
}
function car(c, path, t, color) {
  const i = Math.floor(t);
  const [x, y] = mixPath(path, t, polar),
    [u, v] = mixPath(path, Math.min(path.length - 1, t + 0.3), polar);
  const [a, b] = mixPath(path, Math.max(0, t - 0.3), polar);
  const trail = path.slice(Math.max(0, i - 14), i + 1).map(polar);
  c.save();
  c.globalAlpha = 0.72;
  line(c, [...trail, [x, y]], color, 4);
  c.restore();
  c.save();
  c.translate(x, y);
  c.rotate(Math.atan2(v - b, u - a));
  c.shadowColor = "#0009";
  c.shadowBlur = 6;
  c.fillStyle = "#0c141b";
  for (const front of [-13, 7])
    for (const side of [-11, 6]) c.fillRect(front, side, 8, 5);
  c.fillStyle = color;
  c.beginPath();
  c.roundRect(-16, -8, 32, 16, 4);
  c.fill();
  c.shadowBlur = 0;
  c.fillStyle = "#0c151a";
  c.fillRect(-5, -6, 11, 12);
  c.fillRect(-17, -11, 3, 22);
  c.fillStyle = "#ffffdd";
  c.fillRect(13, -6, 3, 4);
  c.fillRect(13, 2, 3, 4);
  c.fillStyle = "#cb4b36";
  c.fillRect(-13, -6, 2, 12);
  c.restore();
}
function racing(c, race, rival, t) {
  if (race.track !== lastCourse) {
    paintCourse(race.track);
    lastCourse = race.track;
  }
  c.drawImage(staticLayer, 0, 0);
  const j = Math.floor(t),
    lap = (p) => (p[j][0] / 128).toFixed(2);
  text(c, lap(race.paths[1]), 600, 380, 54, palette.current);
  text(c, "laps", 600, 410, 22, "#d2e1da");
  car(c, race.paths[0], t, palette.random);
  if (rival) car(c, rival.paths[1], t, palette.other);
  car(c, race.paths[1], t, palette.current);
  return [
    lap(race.paths[1]),
    lap(race.paths[0]),
    rival && lap(rival.paths[1]),
  ].map((x) => x && x + " laps");
}
function grid(c) {
  c.fillStyle = "#101c22";
  c.fillRect(0, 0, 1200, 750);
  for (let x = 0; x < 1200; x += 32)
    for (let y = 0; y < 750; y += 32) {
      c.fillStyle = "#223139";
      c.fillRect(x, y, 2, 2);
    }
  c.fillStyle = "#182830";
  c.fillRect(280, 55, 640, 640);
  for (let x = 0; x <= 16; x++)
    for (let y = 0; y <= 16; y++)
      disk(c, [280 + x * 40, 55 + y * 40], 2, "#46545b");
}
const pos = ([x, y]) => [280 + x * 640, 55 + y * 640];
function target(c, p, color) {
  disk(c, p, 67, color + "20", color);
  disk(c, p, 9, color);
}
function runner(c, path, t, color, r = 17) {
  const j = Math.floor(t),
    p = mixPath(path, t, pos);
  line(c, [...path.slice(Math.max(0, j - 10), j + 1).map(pos), p], color, 5);
  disk(c, p, r, color, "#111b20");
  disk(c, p, r * 0.35, "#18242c");
}
function near(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]) <= 0.105;
}
function active(c, race, rival, t) {
  grid(c);
  const j = Math.floor(t);
  const pairs = [
    [race.paths[0], palette.random],
    [rival?.paths[1], palette.other],
    [race.paths[1], palette.current],
  ].filter(([p]) => p);
  const formation = !!race.slots;
  if (formation) {
    const slots = [0, 1].map((k) =>
      mixPath(
        race.slots.map((s) => s[k]),
        t,
        pos,
      ),
    );
    line(c, slots, palette.gold, 3);
    slots.forEach((p, i) => {
      target(c, p, palette.gold);
      text(c, String(i + 1), p[0], p[1] - 23, 24, palette.gold);
    });
    for (const [path, color] of pairs)
      for (let k = 0; k < 2; k++) {
        const trajectory = path.map((points) => points[k]);
        runner(c, trajectory, t, color);
        const [x, y] = mixPath(trajectory, t, pos);
        text(c, String(k + 1), x, y + 6, 17, "white");
      }
  } else {
    target(c, mixPath(race.beacon, t, pos), palette.gold);
    for (const [path, color] of pairs) runner(c, path, t, color);
  }
  text(c, formation ? "In formation" : "In range", 1060, 364, 23, "#bccacd");
  function score(path) {
    let hits = 0;
    for (let k = 1; k <= j; k++)
      if (
        formation
          ? path[k].every((p, i) => near(p, race.slots[k][i]))
          : near(path[k], race.beacon[k])
      )
        hits++;
    return hits + " / " + j;
  }
  text(c, score(race.paths[1]), 1060, 411, 34, palette.current);
  return [
    score(race.paths[1]),
    score(race.paths[0]),
    rival && score(rival.paths[1]),
  ];
}
function catchGame(c, race, rival, t) {
  const j = Math.floor(t),
    round = Math.floor(j / 9),
    y = j % 9,
    spark = race.sparks[round];
  const col = (k) => 600 + (k - 4) * 103;
  c.fillStyle = "#102027";
  c.fillRect(0, 0, 1200, 750);
  for (let i = 0; i < 9; i++) {
    c.fillStyle = "#1d313b";
    c.beginPath();
    c.roundRect(col(i) - 49, 95, 98, 554, 10);
    c.fill();
    text(c, String(i + 1), col(i), 690, 24, "#99b3bb");
  }
  const height = 126 + Math.min(8, y + t - j) * 57;
  c.fillStyle = palette.gold;
  c.save();
  c.translate(col(spark), height);
  c.rotate(Math.PI / 4);
  c.fillRect(-14, -14, 28, 28);
  c.restore();
  function paddle(path, color, offset) {
    c.fillStyle = color;
    c.beginPath();
    c.roundRect(col(path[j]) - 44, 604 + offset, 88, 11, 5);
    c.fill();
  }
  paddle(race.paths[0], palette.random, 28);
  if (rival) paddle(rival.paths[1], palette.other, 14);
  paddle(race.paths[1], palette.current, 0);
  text(c, "Round " + (round + 1) + " of 4", 600, 61, 25, "#e0eae7");
  const score = (p) =>
    race.sparks.filter((s, i) => 9 * i + 8 <= j && p[9 * i + 8] === s).length +
    " caught";
  return [
    score(race.paths[1]),
    score(race.paths[0]),
    rival && score(rival.paths[1]),
  ];
}
const renderers = {
  racing,
  pursuit: active,
  formation: active,
  catch: catchGame,
};
