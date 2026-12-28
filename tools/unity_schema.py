"""Extract the ML-Agents wire declarations without importing the legacy client."""

import argparse
import ast
import hashlib
import zipfile
from pathlib import Path

from google.protobuf import descriptor_pb2

SOURCE = "fbb7e54c6327a53f0b7dd615de49414af496e5f766ccc10f175d3731b32bb985"
TARGET = Path(__file__).resolve().parents[1] / "src/playagents/unity_schema.pb"


def build(wheel):
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("expected the official mlagents-envs 1.1.0 wheel")
    bundle = descriptor_pb2.FileDescriptorSet()
    seen = set()

    def include(name):
        if name in seen:
            return
        seen.add(name)
        path = name.removesuffix(".proto") + "_pb2.py"
        tree = ast.parse(files.read(path))
        encoded = next(
            node.value.args[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.keyword) and node.arg == "serialized_pb"
        )
        raw = ast.literal_eval(encoded).encode("latin-1")
        desc = descriptor_pb2.FileDescriptorProto.FromString(raw)
        if desc.name != name:
            raise ValueError(f"incorrect protobuf source for {name}")
        for dependency in desc.dependency:
            include(dependency)
        bundle.file.add().CopyFrom(desc)

    with zipfile.ZipFile(wheel) as files:
        include("mlagents_envs/communicator_objects/unity_message.proto")
    return bundle.SerializeToString(deterministic=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build(args.wheel)
    if args.check:
        if TARGET.read_bytes() != data:
            parser.error("the installed schema differs from the pinned release")
    else:
        TARGET.write_bytes(data)
