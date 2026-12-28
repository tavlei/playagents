"""Loopback-only training monitor and offline racing replays."""

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import numpy as np

from . import api
from .pursuit import Pursuit
from .racing import Racing


def replay(actor, seed):
    env = Racing(1, track_seed=seed)
    rng = np.random.default_rng(8)
    track = env.track[0].tolist()
    paths = []
    for driver in (None, actor):
        obs = env.reset()
        cars = env.state
        path = [cars[0, :2].tolist()]
        for _ in range(env.horizon):
            action = rng.uniform(-1, 1, (1, 2)) if driver is None else driver.act(obs)
            obs, _, _ = env.step(action)
            path.append(cars[0, :2].tolist())
        paths.append(path)
    return {"track": track, "paths": paths}


def pursuit_replay(actor, seed):
    env = Pursuit(2, seed, speed=0.055)
    rng = np.random.default_rng(8)
    env.player[1] = env.player[0]
    env.target[1] = env.target[0]
    env.velocity[1] = env.velocity[0]
    paths = [[p.tolist()] for p in env.player]
    beacon = [env.target[0].tolist()]
    for _ in range(env.horizon):
        action = actor.act(env.observe())
        action[0] = rng.integers(9)
        player, target = env.player, env.target
        env.step(action)
        for path, point in zip(paths, player):
            path.append(point.tolist())
        beacon.append(target[0].tolist())
    return {"beacon": beacon, "paths": paths}


def template(data=None):
    # Escaping < also protects offline exports loaded from previous runs.
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    return (
        Path(__file__)
        .with_name("studio.html")
        .read_text(encoding="utf8")
        .replace("__RUN__", payload)
    )


class Cancelled(Exception):
    pass


class Studio:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.busy = False
        self.runs = {
            "sample": json.loads(
                Path(__file__).with_name("sample.json").read_text(encoding="utf8")
            )
        }
        for file in sorted(
            self.folder.glob("*/run.json"), key=lambda p: p.stat().st_mtime
        )[-20:]:
            try:
                row = json.loads(file.read_text(encoding="utf8"))
                if row["id"] == file.parent.name and row["status"] == "complete":
                    self.runs[row["id"]] = row
            except (OSError, ValueError, TypeError, KeyError):
                continue

    def start(self, seed=0, updates=40, envs=64, algo="sac"):
        if (
            any(type(x) is not int for x in (seed, updates, envs))
            or not 0 <= seed <= 999999
            or not 1 <= updates <= 200
            or not 16 <= envs <= 512
            or algo not in ("sac", "ppo", "a2c")
        ):
            raise ValueError("Invalid training parameters")
        with self.lock:
            if self.busy:
                raise ValueError("Training in progress")
            self.busy = True
            self.cancel.clear()
            key = uuid4().hex
            row = {
                "id": key,
                "algo": algo,
                "game": "racing" if algo == "sac" else "pursuit",
                "seed": seed,
                "updates": updates,
                "envs": envs,
                "status": "training",
                "curve": [],
                "replays": [],
            }
            self.runs[key] = row
            if len(self.runs) > 20:
                del self.runs[next(iter(self.runs))]
            threading.Thread(target=self.execute, args=(row,), daemon=True).start()
            return key

    def execute(self, row):
        start = time.monotonic()
        state = "failed"
        try:
            game = row["game"]
            render = replay if game == "racing" else pursuit_replay

            def progress(step, model):
                if self.cancel.is_set():
                    raise Cancelled
                if step % 128 and step != row["updates"] * 32:
                    return
                result = api.evaluate(model, game)
                metric = (
                    result["mean_laps"] if game == "racing" else result["tracking_rate"]
                )
                traces = [render(model, 73)]
                with self.lock:
                    row["curve"].append([step * row["envs"], metric])
                    row["metrics"] = result
                    row["replays"] = traces
                    row["seconds"] = round(time.monotonic() - start, 2)

            model = api.train(
                api.make(game, row["envs"], row["seed"]),
                row["algo"],
                row["updates"],
                row["seed"],
                callback=progress,
            )
            if self.cancel.is_set():
                raise Cancelled
            traces = [render(model, i) for i in (73, 29, 41)]
            directory = self.folder / row["id"]
            directory.mkdir()
            api.save(model, directory / "actor.pt")
            record = {**row, "replays": traces, "status": "complete"}
            if traces:
                (
                    directory / ("race.html" if game == "racing" else "pursuit.html")
                ).write_text(template(record), encoding="utf8")
            (directory / "run.json").write_text(
                json.dumps(record, allow_nan=False), encoding="utf8"
            )
            with self.lock:
                row["replays"] = traces
            state = "complete"
        except Cancelled:
            state = "cancelled"
        finally:
            with self.lock:
                row["status"] = state
                self.busy = False


def server(studio, port):
    token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.allowed():
                return self.send_error(403)
            if self.path == "/":
                return self.send(
                    200, template().replace("__TOKEN__", token).encode(), "text/html"
                )
            if self.path == "/runs":
                with studio.lock:
                    data = json.dumps(
                        list(studio.runs.values()), allow_nan=False
                    ).encode()
                return self.send(200, data)
            self.send_error(404)

        def do_POST(self):
            if not self.allowed() or self.headers.get("X-Studio") != token:
                return self.send_error(403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError
                payload = json.loads(self.rfile.read(length))
                if self.path == "/train":
                    key = studio.start(**payload)
                elif self.path == "/cancel":
                    studio.cancel.set()
                    key = None
                else:
                    return self.send_error(404)
                self.send(200, json.dumps(key).encode())
            except (ValueError, TypeError):
                self.send(400, b'"Invalid request or training in progress"')

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(folder, port=8765):
    with server(Studio(folder), port) as http:
        print(
            f"Studio: http://127.0.0.1:{http.server_port}/  Runs: {Path(folder).resolve()}",
            flush=True,
        )
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
