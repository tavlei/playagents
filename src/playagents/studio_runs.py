"""Local Studio run storage. Only the training worker writes run artifacts."""

import json
import logging
import re
import threading
import time
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

from . import api
from .checkpoints import atomic_file, checkpoint_info
from .drives import replay_drive
from .export import export_onnx
from .imitation import imitate
from .portable import export_csharp
from .replays import METRICS, RENDERS, SCENARIOS

LOG = logging.getLogger(__name__)
DRIVES = ("drive-ember.json", "drive-marina.json", "drive-ridge.json")
FILES = (
    *DRIVES,
    "actor.pt",
    "actor.onnx",
    "csharp.zip",
    "training.ckpt",
    "run.json",
    "race.html",
    "pursuit.html",
    "formation.html",
    "catch.html",
)
INTERVAL = 4
LIMIT = 20


def template(data=None):
    # No local file names or server credentials in portable replays.
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    return _assets().replace("__RUN__", payload)


@lru_cache(maxsize=1)
def _assets():
    def read(name):
        return Path(__file__).with_name(name).read_text(encoding="utf8")

    return (
        read("studio.html")
        .replace("__STYLES__", read("studio.css"))
        .replace("__RENDER__", read("viewer.js"))
        .replace("__DRIVER__", read("drive.js"))
        .replace("__CONTROLS__", read("studio.js"))
        .replace("__DUEL__", read("duel.js"))
    )


def _write(path, text):
    with atomic_file(path) as f:
        f.write(text.encode("utf8"))


def _files(directory):
    return [
        name
        for name in FILES
        if (directory / name).is_file() and not (directory / name).is_symlink()
    ]


def _validate(game, algo, envs, seed, updates):
    if (
        any(type(x) is not int for x in (seed, updates, envs))
        or not 0 <= seed <= 999999
        or not 1 <= updates <= 200
        or not 16 <= envs <= 512
    ):
        raise ValueError(
            "Choose 16–512 lanes, 1–200 blocks and a seed from 0 to 999999."
        )
    if game not in RENDERS or algo not in (
        ("sac",) if game == "racing" else ("ppo", "a2c")
    ):
        raise ValueError("Unsupported game and algorithm combination.")
    if game == "formation" and envs % 2:
        raise ValueError("Formation needs an even number of agents.")


def _valid_replays(row):
    import numpy as np

    paths, target, shape = {
        "racing": ((2, 129, 2), "track", (128,)),
        "formation": ((2, 33, 2, 2), "slots", (33, 2, 2)),
        "pursuit": ((2, 33, 2), "beacon", (33, 2)),
        "catch": ((2, 36), "sparks", (4,)),
    }[row["game"]]
    if len(row["replays"]) > len(SCENARIOS):
        return False
    for trace in row["replays"]:
        for name, dimensions in (("paths", paths), (target, shape)):
            arr = np.asarray(trace[name])
            if (
                arr.shape != dimensions
                or arr.dtype.kind not in "iuf"
                or not np.isfinite(arr).all()
            ):
                return False
    return True


def _record(file):
    if file.is_symlink() or file.parent.is_symlink() or file.stat().st_size > 2_000_000:
        return None
    row = json.loads(file.read_text(encoding="utf8"))
    if row["id"] != file.parent.name or not re.fullmatch("[0-9a-f]{32}", row["id"]):
        return None
    if row["algo"] == "bc":
        if (
            row["game"] != "racing"
            or type(row["envs"]) is not int
            or not 1 <= row["envs"] <= len(DRIVES)
            or type(row["seed"]) is not int
            or not 0 <= row["seed"] <= 999999
            or row["examples"] != row["envs"] * 128
            or type(row["epochs"]) is not int
            or not 1 <= row["epochs"] <= 200
        ):
            return None
    else:
        _validate(row["game"], row["algo"], row["envs"], row["seed"], 1)
        if type(row["updates"]) is not int or row["updates"] < 1:
            return None
    if row["status"] not in (
        "complete",
        "paused",
        "training",
        "failed",
        "cancelled",
        "interrupted",
    ):
        return None
    if not isinstance(row["curve"], list) or not isinstance(row["replays"], list):
        return None
    if any(type(x) not in (int, float) for pair in row["curve"] for x in pair):
        return None
    if any(len(pair) != 2 for pair in row["curve"]):
        return None
    if type(row.get("seconds", 0)) not in (int, float) or not _valid_replays(row):
        return None
    json.dumps(row, allow_nan=False)
    if row["status"] == "training":
        row["status"] = "interrupted"
    row["files"] = _files(file.parent)
    return row


class PauseRequested(Exception):
    pass


class Cancelled(Exception):
    pass


class Studio:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.pause_requested = threading.Event()
        self.worker = None
        self.active = None
        self.revision = 0
        self.runs = {
            "sample": json.loads(
                Path(__file__).with_name("sample.json").read_text(encoding="utf8")
            )
        }
        history = []
        for file in self.folder.glob("*/run.json"):
            try:
                if not file.is_symlink() and not file.parent.is_symlink():
                    history.append((file.stat().st_mtime_ns, file))
            except OSError:
                continue
        loaded = []
        for _, file in sorted(history, reverse=True):
            try:
                row = _record(file)
                if row:
                    loaded.append(row)
                if len(loaded) >= LIMIT:
                    break
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                RecursionError,
            ):
                LOG.warning("Ignoring unreadable Studio record %s", file)
        self.runs.update((row["id"], row) for row in reversed(loaded))

    @property
    def busy(self):
        return self.active is not None

    def start(self, seed=0, updates=40, envs=64, algo="sac", game=None):
        if game is None:
            game = "racing" if algo == "sac" else "pursuit"
        _validate(game, algo, envs, seed, updates)
        row = {
            "game": game,
            "algo": algo,
            "envs": envs,
            "seed": seed,
            "updates": updates,
            "curve": [],
            "replays": [],
        }
        return self._launch(row)

    def teach(self, key, drives):
        """Rebuild a small batch of demonstrations using only known Studio tracks."""
        import numpy as np

        if not isinstance(drives, list) or not 1 <= len(drives) <= len(DRIVES):
            raise ValueError("Choose up to three completed drives.")
        with self.lock:
            parent = self.runs.get(key)
            if (
                not parent
                or parent["game"] != "racing"
                or parent["status"] == "training"
            ):
                raise ValueError("Choose a recorded Racing run.")
            if self.busy:
                raise ValueError("A run is already training.")
        files = {}
        for drive in drives:
            index = drive["index"]
            if (
                type(index) is not int
                or not 0 <= index < len(parent["replays"])
                or DRIVES[index] in files
            ):
                raise ValueError("Each demonstration needs its own track.")
            trace = parent["replays"][index]
            files[DRIVES[index]] = {
                "format": "playagents.racing.v1",
                "track": trace["track"],
                "initial_radius": trace["paths"][1][0][1],
                "actions": drive["actions"],
            }
        obs, controls, scores = zip(*(replay_drive(data) for data in files.values()))
        row = {
            "parent": key,
            "game": "racing",
            "algo": "bc",
            "envs": len(files),
            "seed": parent["seed"],
            "epochs": 16,
            "examples": 128 * len(files),
            "curve": [],
            "replays": [],
            "demonstrations": dict(zip(files, scores)),
        }
        return self._launch(
            row, demonstrations=(np.vstack(obs), np.vstack(controls), files)
        )

    def extend(self, key, updates):
        if type(updates) is not int or not 1 <= updates <= 200:
            raise ValueError("Choose 1–200 additional blocks.")
        with self.lock:
            parent = self.runs.get(key)
            if (
                not parent
                or parent["status"] == "training"
                or parent["algo"] == "bc"
                or "training.ckpt" not in parent.get("files", [])
            ):
                raise ValueError("This run has no saved training state.")
            row = {k: parent[k] for k in ("game", "algo", "envs", "seed", "curve")}
            row["curve"] = list(row["curve"])
        src = self.artifact(key, "training.ckpt")
        if src is None:
            raise ValueError("Checkpoint missing from this run.")
        state = checkpoint_info(src)
        if any(state[k] != row[k] for k in ("game", "algo", "envs", "seed")):
            raise ValueError("The checkpoint does not belong to this run.")
        start = state["updates"]
        row["curve"] = [p for p in row["curve"] if p[0] <= start * row["envs"] * 32]
        row.update(parent=key, updates=start + updates, start=start, replays=[])
        return self._launch(row, src)

    def artifact(self, key, name):
        if (
            name not in FILES
            or not isinstance(key, str)
            or not re.fullmatch("[a-f0-9]{32}", key)
        ):
            return None
        with self.lock:
            if name not in self.runs.get(key, {}).get("files", []):
                return None
        path = self.folder / key / name
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return None
        return path

    def _launch(self, row, source=None, *, demonstrations=None):
        with self.lock:
            if self.busy:
                raise ValueError("A run is already training.")
            key = uuid4().hex
            directory = self.folder / key
            directory.mkdir()
            row.update(id=key, status="training", saved_updates=0, files=[])
            _write(directory / "run.json", json.dumps(row, allow_nan=False))
            self.cancel.clear()
            self.pause_requested.clear()
            self.active = key
            self.runs[key] = row.copy()
            if len(self.runs) > LIMIT + 1:
                del self.runs[next(k for k in self.runs if k != "sample")]
            self.revision += 1
            self.worker = threading.Thread(
                target=self.execute, args=(row, source, demonstrations), daemon=True
            )
            self.worker.start()
            return key

    def pause(self, key):
        with self.lock:
            if not self.active or key != self.active:
                raise ValueError("Select the active run to pause it.")
            if self.runs[key]["algo"] == "bc":
                raise ValueError("Behavior cloning runs cannot pause.")
            self.pause_requested.set()

    def stop(self, key):
        with self.lock:
            if not self.active or key != self.active:
                raise ValueError("Select the active run to stop it.")
            self.cancel.set()

    def _publish(self, row):
        directory = self.folder / row["id"]
        row["files"] = _files(directory)
        _write(directory / "run.json", json.dumps(row, allow_nan=False))
        with self.lock:
            self.runs[row["id"]] = row.copy()
            self.revision += 1

    def execute(self, row, source, demonstrations=None):
        start = time.monotonic()
        game = row["game"]
        render = RENDERS[game]
        directory = self.folder / row["id"]
        checkpoint = directory / "training.ckpt"
        last_model = None
        try:

            def preview(samples, model):
                result = api.evaluate(model, game)
                row.update(
                    curve=[*row["curve"], [samples, result[METRICS[game]]]],
                    metrics=result,
                    replays=[render(model, SCENARIOS[0])],
                    seconds=round(time.monotonic() - start, 2),
                )
                self._publish(row)
                if self.cancel.is_set():
                    raise Cancelled

            def progress(step, model):
                nonlocal last_model
                if step % (32 * INTERVAL) and step != row["updates"] * 32:
                    if self.cancel.is_set():
                        raise Cancelled
                    return
                last_model = model
                row["saved_updates"] = step // 32
                preview(step * row["envs"], model)
                if self.pause_requested.is_set() and step < row["updates"] * 32:
                    raise PauseRequested

            def cloning(epoch, model, loss):
                if self.cancel.is_set():
                    raise Cancelled
                row["loss"] = loss
                if epoch % 2 == 0 or epoch == row["epochs"]:
                    preview(epoch * row["examples"], model)

            options = {
                "callback": progress,
                "checkpoint": checkpoint,
                "checkpoint_every": INTERVAL,
            }
            try:
                if demonstrations is not None:
                    obs, controls, files = demonstrations
                    for name, data in files.items():
                        _write(directory / name, json.dumps(data, allow_nan=False))
                    model = imitate(
                        api.GAMES[game],
                        obs,
                        controls,
                        seed=row["seed"],
                        epochs=row["epochs"],
                        callback=cloning,
                    )
                elif source:
                    model = api.resume(source, row["updates"] - row["start"], **options)
                else:
                    env = api.make(game, row["envs"], row["seed"])
                    model = api.train(
                        env, row["algo"], row["updates"], row["seed"], **options
                    )
                status = "complete"
            except PauseRequested:
                model = last_model
                status = "paused"
            if self.cancel.is_set():
                raise Cancelled
            api.save(model, directory / "actor.pt")
            export_csharp(model, api.GAMES[game], directory / "csharp.zip")
            if find_spec("onnx") is not None:
                try:
                    export_onnx(model, api.GAMES[game], directory / "actor.onnx")
                except Exception:
                    LOG.exception("Optional ONNX export failed")
                    row["warning"] = (
                        "ONNX export failed. The PyTorch actor is available."
                    )
            row.update(replays=[render(model, i) for i in SCENARIOS], status=status)
            filename = "race.html" if game == "racing" else game + ".html"
            _write(directory / filename, template(row))
        except Cancelled:
            row["status"] = "cancelled"
        except Exception as error:
            LOG.exception("Training failed for %s", row["id"])
            row.update(
                status="failed",
                error=f"{type(error).__name__} during training. See the Studio terminal for details.",
            )
        finally:
            try:
                self._publish(row)
            except (OSError, ValueError, TypeError):
                LOG.exception("Could not persist run")
                with self.lock:
                    self.runs[row["id"]] = {
                        **self.runs[row["id"]],
                        "status": "failed",
                        "error": "Unable to save results. Check disk space and folder permissions.",
                    }
                    self.revision += 1
            finally:
                with self.lock:
                    self.active = None
