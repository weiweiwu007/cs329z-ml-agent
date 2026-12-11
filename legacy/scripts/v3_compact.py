#!/usr/bin/env python3
"""Losslessly hardlink identical V3 artifacts in sealed runs on the same volume.

Use --root STUDY to preview. Add --execute --manifest NEW.jsonl to apply.
Source artifacts, prior studies, unsealed arms, and unlisted files are untouched.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import uuid
from collections import defaultdict
from pathlib import Path

from deduplicate_completed_artifacts import (
    EPOCH,
    SHA256,
    TRIAL,
    Artifact,
    fingerprint,
    hash_file,
    now,
    read_json,
    regular,
)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def collect(root, folder, protocol, summary, marker_hash):
    marker = folder / "summary.json"
    manifest, _ = read_json(folder / "manifest.json", root)
    task, seed, arm = folder.relative_to(root / "runs").parts
    require(re.fullmatch(r"seed-\d+", seed) and arm in {"A", "B", "C", "D"}, "Invalid arm path.")
    identity = {
        "study_id": protocol["study_id"],
        "design_version": "v3-plan-screen",
        "task": task,
        "seed": int(seed[5:]),
        "arm": arm,
        "protocol_hash": digest(protocol),
    }
    require(
        all(summary.get(k) == manifest.get(k) == v for k, v in identity.items()),
        f"Run identity mismatch: {folder}",
    )
    require(summary["stop_reason"] in ("plan_exhausted", "compute_budget"), "Unsealed arm.")
    segments = summary["segments"]
    require(segments and segments[0]["stage"] == "baseline", "Missing shared baseline.")
    artifacts = []
    seen = set()
    for row in segments[1:]:
        rel = row["artifact_dir"]
        require(
            re.fullmatch(r"round-\d+/candidate-\d+/(?:screen|full|promotion)", rel)
            and rel not in seen
            and rel.endswith("/" + row["stage"]),
            "Invalid stage path.",
        )
        seen.add(rel)
        stage = folder / rel
        receipt = stage / "result.json"
        result, receipt_hash = read_json(receipt, root)
        recipe, _ = read_json(stage / "recipe.json", root)
        require(
            result["status"] == row["status"] and digest(recipe) == row["recipe_hash"],
            f"Stage differs from sealed summary: {stage}",
        )
        for name, expected in sorted(result["artifact_hashes"].items()):
            if name not in TRIAL and not EPOCH.fullmatch(name):
                continue
            path = stage / name
            actual, info = hash_file(path, root)
            require(SHA256.fullmatch(expected) and actual == expected, f"Hash mismatch: {path}")
            if (
                not info.st_size
                or hasattr(os, "listxattr")
                and os.listxattr(path, follow_symlinks=False)
            ):
                continue
            artifacts.append(
                Artifact(
                    path, root, expected, info, receipt, receipt_hash, marker, marker_hash, False
                )
            )
    return artifacts


def inventory(artifacts):
    return digest(
        sorted((str(a.path.relative_to(a.owner)), a.expected, a.info.st_size) for a in artifacts)
    )


def replacements(artifacts):
    groups = defaultdict(lambda: defaultdict(list))
    for a in artifacts:
        groups[a.group()][a.info.st_ino].append(a)
    pairs, released = [], 0
    for inodes in groups.values():
        # Both ends must have all inode aliases inside the selected sealed arms.
        safe = [aliases for aliases in inodes.values() if len(aliases) == aliases[0].info.st_nlink]
        safe.sort(key=lambda aliases: (-len(aliases), str(aliases[0].path)))
        if len(safe) < 2:
            continue
        source = safe[0][0]
        for aliases in safe[1:]:
            released += aliases[0].info.st_blocks * 512
            pairs.extend((source, target) for target in aliases)
    return pairs, released


def link(source, target):
    require(source.group() == target.group(), "Hard link requires identical bytes and permissions.")
    for a in (source, target):
        require(
            fingerprint(regular(a.path, a.owner)) == fingerprint(a.info),
            f"Artifact changed during compaction: {a.path}",
        )
    temporary = target.path.with_name(f".{target.path.name}.link-{uuid.uuid4().hex}")
    try:
        os.link(source.path, temporary, follow_symlinks=False)
        require(fingerprint(temporary.lstat()) == fingerprint(source.info), "Wrong source inode.")
        os.replace(temporary, target.path)
        fd = os.open(target.path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--manifest", type=Path, help="New JSONL receipt outside runs/.")
    args = p.parse_args(argv)
    if args.execute and not args.manifest:
        p.error("--execute requires --manifest")
    root = args.root.resolve(strict=True)
    protocol, protocol_file_hash = read_json(root / "protocol.json", root)
    require(
        protocol.get("status") == "approved" and protocol.get("design_version") == "v3-plan-screen",
        "Only an approved v3-plan-screen study is eligible.",
    )
    if args.manifest:
        pth = args.manifest.parent.resolve(strict=True) / args.manifest.name
        require(not pth.is_relative_to(root / "runs"), "Save the manifest outside runs/.")
    runs, skipped, artifacts = [], [], []
    with contextlib.ExitStack() as stack:
        stream = stack.enter_context(pth.open("x")) if args.manifest else None

        def audit(event, **fields):
            if stream:
                stream.write(
                    json.dumps({"event": event, "timestamp": now(), **fields}, sort_keys=True)
                    + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())

        audit(
            "started",
            root=str(root),
            execute=args.execute,
            protocol_sha256=protocol_file_hash,
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        for marker in sorted((root / "runs").glob("*/seed-*/*/summary.json")):
            summary, _ = read_json(marker, root)
            if summary.get("completed") is not True:
                skipped.append(str(marker.parent.relative_to(root)))
                continue
            task, seed, arm = marker.parent.relative_to(root / "runs").parts
            lock = root / "locks" / f"{task}-{int(seed[5:])}-{arm}.lock"
            regular(lock, root)
            fd = stack.enter_context(lock.open("r"))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                skipped.append(str(marker.parent.relative_to(root)))
                continue
            summary, marker_hash = read_json(marker, root)
            require(summary.get("completed") is True, "Arm became unsealed while acquiring lock.")
            artifacts.extend(collect(root, marker.parent, protocol, summary, marker_hash))
            runs.append(str(marker.parent.relative_to(root)))
        before = inventory(artifacts)
        pairs, recovered = replacements(artifacts)
        summary = {
            "eligible_files": len(artifacts),
            "planned_links": len(pairs),
            "sealed_runs": runs,
            "skipped_runs": skipped,
            "replaceable_allocated_bytes": recovered,
            "inventory_sha256": before,
            "free_before": shutil.disk_usage(root).free,
        }
        audit("plan", **summary)
        for src, dst in pairs:
            detail = {
                "source": str(src.path.relative_to(root)),
                "destination": str(dst.path.relative_to(root)),
                "sha256": src.expected,
                "stage_receipt_sha256": dst.receipt_hash,
                "arm_summary_sha256": dst.marker_hash,
                "old_inode": dst.info.st_ino,
                "new_inode": src.info.st_ino,
            }
            audit("planned", **detail)
            if args.execute:
                link(src, dst)
                audit("replaced", **detail)
        if args.execute:
            hashes = {}
            for a in artifacts:
                info = regular(a.path, root)
                signature = fingerprint(info)
                if signature not in hashes:
                    hashes[signature] = hash_file(a.path, root)[0]
                require(
                    hashes[signature] == a.expected, f"Post-compaction content changed: {a.path}"
                )
                a.info = info
            for document, expected in {(a.receipt, a.receipt_hash) for a in artifacts} | {
                (a.marker, a.marker_hash) for a in artifacts
            }:
                require(hash_file(document, root)[0] == expected, f"Receipt changed: {document}")
            summary["verified_inventory_sha256"] = inventory(artifacts)
            require(summary["verified_inventory_sha256"] == before, "Artifact inventories differ.")
        summary["free_after"] = shutil.disk_usage(root).free
        audit("finished", **summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
