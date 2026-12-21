"""Create a structure-prior-tempered MPC1 variant from a C base model.

Scaling every structure log-prior by ``alpha`` in (0,1] flattens structural
preferences without changing any terminal conditional distribution.  This
creates a complementary Markov-PCFG stream for FusionEqual4: the global
enumeration is less concentrated on a few high-prior structures, which is the
same diversity effect that makes the heterogeneous FusionEqual3 portfolio
strong at long budgets.  Only the ranking of the original normalized model is
changed; this script does not train on or read test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


def read_model(path: Path):
    with path.open("rb") as stream:
        magic = stream.read(4)
        if magic != b"MPC1":
            raise ValueError("not an MPC1 model")
        (key_count,) = struct.unpack("<I", stream.read(4))
        keys = []
        for _ in range(key_count):
            class_id, length, count = struct.unpack("<BBI", stream.read(6))
            segments = []
            for _ in range(count):
                text = stream.read(length).decode("ascii")
                (logp,) = struct.unpack("<d", stream.read(8))
                segments.append((text, logp))
            keys.append((class_id, length, segments))
        (structure_count,) = struct.unpack("<I", stream.read(4))
        structures = []
        for _ in range(structure_count):
            (logp,) = struct.unpack("<d", stream.read(8))
            (count,) = struct.unpack("<B", stream.read(1))
            ids = list(struct.unpack(f"<{count}H", stream.read(2 * count)))
            structures.append((logp, ids))
        if stream.read(1):
            raise ValueError("trailing model bytes")
    return keys, structures


def write_model(path: Path, keys, structures):
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sI", b"MPC1", len(keys)))
        for class_id, length, segments in keys:
            stream.write(struct.pack("<BBI", class_id, length, len(segments)))
            for text, logp in segments:
                stream.write(text.encode("ascii"))
                stream.write(struct.pack("<d", logp))
        stream.write(struct.pack("<I", len(structures)))
        for logp, ids in structures:
            stream.write(struct.pack("<dB", logp, len(ids)))
            stream.write(struct.pack(f"<{len(ids)}H", *ids))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.25)
    args = parser.parse_args()
    alpha = args.alpha
    if not 0.0 <= alpha <= 1.0:
        raise SystemExit("structure scale must be in [0, 1]")
    keys, structures = read_model(args.input)
    new_structures = [(alpha * logp, ids) for logp, ids in structures]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_model(args.output, keys, new_structures)
    print(json.dumps({
        "input": str(args.input),
        "output": str(args.output),
        "structure_scale": alpha,
        "keys": len(keys),
        "structures": len(structures),
        "output_sha256": sha256(args.output),
        "output_bytes": args.output.stat().st_size,
    }), flush=True)


if __name__ == "__main__":
    main()
