"""Loopback transport for trusted, headless ML-Agents 1.5 players.

Unity initiates each unary exchange. Its current observation waits for the next
trainer command. Serialize calls so a reset or action always answers exactly
one outstanding observation. See NOTICE.txt for schema provenance.
"""

import math
import os
import plistlib
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from importlib.resources import files
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event
from time import monotonic
from uuid import UUID

SERVICE = "communicator_objects.UnityToExternalProto"
ENGINE = UUID("e951342c-4f7e-11ea-b238-784f4387d1f7")
VERSION = "1.5.0"
MISSING = "Install playagents[unity] or run with uv run --extra unity."


@cache
def message_type():
    try:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    except ImportError as exc:
        raise ImportError(MISSING) from exc
    raw = (files("playagents") / "unity_schema.pb").read_bytes()
    schema = descriptor_pb2.FileDescriptorSet.FromString(raw)
    pool = descriptor_pool.DescriptorPool()
    for descriptor in schema.file:
        pool.Add(descriptor)
    return message_factory.GetMessageClass(
        pool.FindMessageTypeByName("communicator_objects.UnityMessageProto")
    )


def command(status=200):
    message = message_type()()
    message.header.status = status
    return message


def executable(player):
    path = Path(player).expanduser().resolve(strict=True)
    if path.suffix.lower() == ".app" and path.is_dir():
        with (path / "Contents/Info.plist").open("rb") as handle:
            try:
                name = plistlib.load(handle)["CFBundleExecutable"]
            except (KeyError, plistlib.InvalidFileException) as exc:
                raise ValueError("invalid Unity application bundle") from exc
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError("invalid player executable name")
        path = path / "Contents/MacOS" / name
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("expected a playable .app or an executable file")
    return str(path)


class Player:
    """Own one gRPC service and one child process. Use as a context manager."""

    def __init__(
        self, player, *, scene=None, seed=0, time_scale=20, timeout=30, log=None
    ):
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("Unity needs a nonnegative signed 32-bit seed")
        if not 0 < time_scale <= 100 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(
                "time_scale must be in (0, 100] and timeout must be positive"
            )
        self.program = executable(player)
        self.args = ["-batchmode", "-nographics"]
        if scene:
            self.args.extend(["--mlagents-scene-name", scene])
        if log is not None:
            path = Path(log).resolve()
            if path == Path(self.program) or path.is_dir():
                raise ValueError("choose a separate player log file")
            self.args.extend(["-logFile", str(path)])
        self.seed = seed
        self.time_scale = time_scale
        self.timeout = timeout
        self.incoming = SimpleQueue()
        self.outgoing = SimpleQueue()
        self.closing = Event()
        self.server = self.executor = self.process = None
        self.started = False
        self.exchanges = 0

    def _respond(self, request, context):
        self.incoming.put(request)
        while not self.closing.is_set() and context.is_active():
            try:
                return self.outgoing.get(timeout=0.2)
            except Empty:
                pass
        return command(400)

    def _receive(self):
        deadline = monotonic() + self.timeout
        while not self.closing.is_set():
            code = self.process.poll()
            if code is not None:
                raise RuntimeError(
                    f"Unity player exited with status {code}. Check its log."
                )
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    "Unity timed out. Check the scene, player log and ML-Agents behavior."
                )
            try:
                msg = self.incoming.get(timeout=min(0.2, remaining))
            except Empty:
                continue
            if msg.header.status != 200:
                raise RuntimeError(
                    f"Unity ended the session with status {msg.header.status}"
                )
            return msg.unity_output
        raise RuntimeError("Unity player is closed")

    def __enter__(self):
        try:
            import grpc
        except ImportError as exc:
            raise ImportError(MISSING) from exc
        if self.server is not None or self.closing.is_set():
            raise RuntimeError("open a new Unity session")
        try:
            message = message_type()
            handler = grpc.unary_unary_rpc_method_handler(
                self._respond,
                request_deserializer=message.FromString,
                response_serializer=message.SerializeToString,
            )
            self.executor = ThreadPoolExecutor(max_workers=1)
            self.server = grpc.server(
                self.executor, options=(("grpc.so_reuseport", 0),)
            )
            self.server.add_generic_rpc_handlers(
                (grpc.method_handlers_generic_handler(SERVICE, {"Exchange": handler}),)
            )
            self.port = self.server.add_insecure_port("127.0.0.1:0")
            self.process = subprocess.Popen(
                [self.program, *self.args, "--mlagents-port", str(self.port)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.server.start()
            self.started = True
            self.initial = self._receive().rl_initialization_output
            version = self.initial.communication_version
            if version != VERSION:
                raise ValueError(
                    f"unsupported ML-Agents protocol {version!r}. Expected {VERSION}."
                )
            reply = command()
            init = reply.unity_input.rl_initialization_input
            init.seed = self.seed
            init.communication_version = VERSION
            init.package_version = "1.1.0"
            init.num_areas = 1
            init.capabilities.baseRLCapabilities = True
            init.capabilities.hybridActions = True
            init.capabilities.multiAgentGroups = True
            self.handshake = self.exchange(reply)
            return self
        except BaseException:
            self.close()
            raise

    def exchange(self, message):
        if not self.started or self.closing.is_set():
            raise RuntimeError("Unity player is closed")
        self.outgoing.put(message)
        self.exchanges += 1
        return self._receive()

    def reset(self):
        message = command()
        reset = message.unity_input.rl_input
        reset.command = 1
        # Side channels use little-endian UUIDs, a payload length and typed fields.
        reset.side_channel = ENGINE.bytes_le + struct.pack(
            "<iif", 8, 2, self.time_scale
        )
        return self.exchange(message)

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.closing.is_set():
            return
        self.closing.set()
        if self.started:
            self.outgoing.put(command(400))
        try:
            if self.process is not None:
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
        finally:
            if self.server is not None:
                self.server.stop(0).wait(timeout=2)
            if self.executor is not None:
                self.executor.shutdown(wait=True)
            # Drop the bound handler cycle so repeated runs free gRPC sockets now.
            self.server = self.executor = None
