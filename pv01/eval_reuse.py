"""Import rendered evaluation arms from a completed run with the same protocol."""
from __future__ import annotations

import errno
import filecmp
import json
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path

from filelock import FileLock

from eval import (check_cache, image_path, load_eval_prompts, method_names, proto_dir, protocol_identity,
                  read_protocol, shard_jobs, write_score_rows)
from pv01.artifacts import checkpoint_identity, read_json, write_json


# Equal keys identify the same scorer. Legacy Aesthetic used the identical scorer and weights.
SCORE_ALIASES = {"aesthetic_linear_dpo": "aesthetic"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"


def _check_png(path, resolution):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid source image {path}")
    with path.open("rb") as image:
        header = image.read(24)
        end = b""
        if len(header) == 24:
            image.seek(-len(PNG_END), os.SEEK_END)
            end = image.read()
    if (len(header) != 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR"
            or struct.unpack(">II", header[16:24]) != (resolution, resolution) or end != PNG_END):
        raise ValueError(f"Unexpected PNG format or resolution in {path}")


def _install_image(source, destination):
    if destination.exists() or destination.is_symlink():
        if (destination.is_symlink() or not destination.is_file()
                or not (destination.samefile(source) or filecmp.cmp(source, destination, shallow=False))):
            raise ValueError(f"Existing destination image differs from {source}: {destination}")
        return
    try:
        os.link(source, destination)
        return
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOSYS, errno.ENOTSUP):
            raise

    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _read_scores(path, expected, require_complete=False):
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                key = row["i"], row["s"]
                if key not in expected or key in rows or row["set"] != expected[key]:
                    raise ValueError(f"Unexpected or duplicate cached score {key} in {path}")
                rows[key] = row
    if require_complete and rows.keys() != expected.keys():
        raise ValueError(f"Expected {len(expected)} cached prompt/seed rows in {path}")
    return rows


def compatible_scores(row, metrics):
    values = {}
    for metric in metrics:
        source_key = metric if metric in row else SCORE_ALIASES.get(metric)
        if source_key in row:
            score = row[source_key]
            if not isinstance(score, (float, int)) or not math.isfinite(score):
                raise ValueError(f"Invalid cached {source_key} score for prompt {row['i']}, seed {row['s']}")
            values[metric] = score
    return values


def reuse_images(a, source_root, names, *, require_scores=False):
    """Seed an isolated eval cache with identical renders and equivalent scores for selected arms."""
    source = Path(source_root).resolve()
    root = Path(proto_dir(a)).resolve()
    if root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Source and destination evaluation directories must be independent")
    specs = dict(zip(method_names(a), a.methods))
    names = tuple(names)
    if not names or len(set(names)) != len(names) or any(
        name not in specs or Path(name).name != name or name in {".", ".."} for name in names
    ):
        raise ValueError("Reuse requires distinct methods from the requested evaluation")

    items = load_eval_prompts(a)
    if source.name != root.name or read_protocol(source / "protocol.json") != protocol_identity(a, items):
        raise ValueError(f"Source evaluation does not match the requested rendering protocol: {source}")
    if read_json(source / "prompts.json") != [list(item) for item in items]:
        raise ValueError(f"Source evaluation prompt order differs: {source}")
    identities = {name: checkpoint_identity(specs[name]) for name in names}
    jobs_by_shard = [shard_jobs(a, items, shard) for shard in range(a.num_shards)]
    metrics = a.scorers.split(",")
    scores = {}
    for name, identity in identities.items():
        if read_json(source / name / "checkpoint.json") != identity:
            raise ValueError(f"Source checkpoint for {name} differs from the requested checkpoint")
        for shard, jobs in enumerate(jobs_by_shard):
            if not jobs:
                continue
            expected = {(i, seed): items[i][0] for i, seed in jobs}
            rows = _read_scores(source / name / f"scores.shard{shard}.jsonl", expected, True)
            values = {key: compatible_scores(row, metrics) for key, row in rows.items()}
            if require_scores and any(len(row) != len(metrics) for row in values.values()):
                raise ValueError(f"{source / name}: missing required cached scores in shard {shard}")
            scores[name, shard] = values
            for i, seed in jobs:
                _check_png(image_path(source / name, i, seed), a.resolution)

    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".eval-reuse.lock")):
        check_cache(root / "protocol.json", protocol_identity(a, items), reader=read_protocol,
                    legacy_manifest=root / "prompts.json")
        write_json(root / "prompts.json", items)
        for name, identity in identities.items():
            odir = root / name
            odir.mkdir(exist_ok=True)
            if odir.resolve() != odir:
                raise ValueError(f"Destination method directory must be local to the evaluation: {odir}")
            check_cache(odir / "checkpoint.json", identity)
            for shard, jobs in enumerate(jobs_by_shard):
                if not jobs:
                    continue
                path = odir / f"scores.shard{shard}.jsonl"
                expected = {(i, seed): items[i][0] for i, seed in jobs}
                records = _read_scores(path, expected)
                for i, seed in jobs:
                    key = i, seed
                    _install_image(image_path(source / name, *key), image_path(odir, *key))
                    row = records.setdefault(key, {"i": i, "s": seed, "set": expected[key]})
                    for metric, score in scores[name, shard][key].items():
                        row.setdefault(metric, score)
                write_score_rows(path, records)
    return {name: sum(map(len, jobs_by_shard)) for name in names}
