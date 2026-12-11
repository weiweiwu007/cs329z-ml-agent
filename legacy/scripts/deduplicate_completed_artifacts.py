#!/usr/bin/env python3
"""Losslessly share identical, receipt-verified artifacts of completed searches.

Dry run (no files written):
  python scripts/deduplicate_completed_artifacts.py --root /home/study
Apply, with a new audit file outside every run/baseline directory:
  python scripts/deduplicate_completed_artifacts.py --root /home/study \
    --baseline /home/baselines/task/seed-1/baseline --execute \
    --manifest /home/study/dedup-20261119.jsonl

Only summary-complete searches and completed, explicitly supplied baselines are read.
Baselines are canonical sources only: their paths/bytes are never replaced. During
execution a search's normal .run.lock excludes cooperating workflow writers. Existing
locks, including stale ones, are never removed. No live/incomplete run is modified.

All source data, paths, hashes, and scientific outputs remain identical. Hard links
share an inode, so these completed artifacts must remain immutable afterwards. Files
with existing extra hard links are retained as canonical sources, never replaced;
this avoids altering aliases outside the inspected run. The tool does not compress,
delete unique content, deduplicate logs/state, or modify pipeline source code.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

PREPARED = {"train.npz", "validation.npz", "train.jsonl", "validation.jsonl", "initial_weights.pt"}
TRIAL = {
    "train_tokens.npz",
    "validation_tokens.npz",
    "validation_outputs.npz",
    "initial_state.pt",
    "checkpoint.pt",
}
EPOCH = re.compile(r"epochs/epoch-\d+\.(?:pt|outputs\.npz)\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def now():
    return dt.datetime.now(dt.UTC).isoformat()


def fingerprint(info):
    # ctime/nlink change when another hard link is created; payload identity does not.
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        stat.S_IMODE(info.st_mode),
        info.st_uid,
        info.st_gid,
    )


def inode(info):
    return {
        "device": info.st_dev,
        "inode": info.st_ino,
        "links": info.st_nlink,
        "bytes": info.st_size,
        "allocated_bytes": info.st_blocks * 512,
        "mode": stat.S_IMODE(info.st_mode),
        "uid": info.st_uid,
        "gid": info.st_gid,
        "mtime_ns": info.st_mtime_ns,
    }


def regular(path, owner):
    relative = path.relative_to(owner)
    current = owner
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink is not eligible: {current}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Not a regular file: {path}")
    return info


def hash_file(path, owner):
    before = regular(path, owner)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        if fingerprint(os.fstat(stream.fileno())) != fingerprint(before):
            raise ValueError(f"File changed before hashing: {path}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    if fingerprint(before) != fingerprint(after) or fingerprint(
        regular(path, owner)
    ) != fingerprint(after):
        raise ValueError(f"File changed while hashing: {path}")
    return digest, after


def read_json(path, owner):
    expected, _ = hash_file(path, owner)
    result = json.loads(path.read_text())
    if hash_file(path, owner)[0] != expected:
        raise ValueError(f"Receipt changed while reading: {path}")
    return result, expected


@dataclass
class Artifact:
    path: Path
    owner: Path
    expected: str
    info: os.stat_result
    receipt: Path
    receipt_hash: str
    marker: Path
    marker_hash: str
    baseline: bool

    def group(self):
        return (
            self.expected,
            self.info.st_size,
            self.info.st_dev,
            stat.S_IMODE(self.info.st_mode),
            self.info.st_uid,
            self.info.st_gid,
        )


def discover(roots):
    found = set()
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Search root is not a directory: {root}")
        for current, directories, names in os.walk(root, followlinks=False):
            current = Path(current)
            directories[:] = sorted(d for d in directories if not (current / d).is_symlink())
            if "baseline.json" in names:
                directories[:] = []
            elif "summary.json" in names:
                found.add(current)
                directories[:] = []
            elif (
                "state.json" in names
                or "manifest.json" in names
                and current.name in {"prepared", "trials"}
            ):
                # An incomplete search is never searched for nested completed-looking files.
                directories[:] = []
    return sorted(found)


@contextlib.contextmanager
def lock_run(owner):
    path = owner / ".run.lock"
    with path.open("x") as stream:
        json.dump(
            {"pid": os.getpid(), "timestamp": now(), "operation": "artifact_deduplication"}, stream
        )
        stream.flush()
        os.fsync(stream.fileno())
        held = os.fstat(stream.fileno())
    try:
        yield
    finally:
        # Never unlink a replacement lock owned by another process.
        if path.exists() and fingerprint(path.lstat()) == fingerprint(held):
            path.unlink()


def collect(owner, *, baseline, warnings):
    marker = owner / ("baseline.json" if baseline else "summary.json")
    summary, marker_hash = read_json(marker, owner)
    if baseline:
        if (
            summary.get("kind") != "shared_baseline"
            or summary.get("result", {}).get("status") != "completed"
        ):
            raise ValueError(f"Source baseline is not completed: {owner}")
        trials = [owner / "trial-0000"]
    else:
        ids = summary.get("trial_ids")
        if (
            not summary.get("run_id")
            or not summary.get("stop_reason")
            or not isinstance(ids, list)
            or len(ids) != summary.get("total_trials")
            or any(not isinstance(t, str) or not re.fullmatch(r"trial-\d+", t) for t in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(f"Incomplete or invalid search summary: {marker}")
        trials = [owner / "trials" / name for name in ids]
    artifacts = []

    def add_receipt(folder, receipt, allowed, completed=False):
        document, receipt_hash = read_json(receipt, owner)
        if completed and document.get("status") != "completed":
            return
        hashes = document.get("artifact_hashes")
        if not isinstance(hashes, dict):
            raise ValueError(f"Missing artifact hashes: {receipt}")  # noqa: TRY004
        if baseline and completed and hashes != summary["result"].get("artifact_hashes"):
            raise ValueError(f"Baseline result disagrees with its completion receipt: {receipt}")
        for name, expected in sorted(hashes.items()):
            if not allowed(name):
                continue
            if not isinstance(expected, str) or not SHA256.fullmatch(expected):
                raise ValueError(f"Invalid SHA-256 for {name} in {receipt}")
            path = folder / name
            actual, info = hash_file(path, owner)
            if actual != expected:
                raise ValueError(f"Artifact hash mismatch: {path}")
            # No silent replacement of ACLs, resource forks, or other extended metadata.
            if hasattr(os, "listxattr") and os.listxattr(path, follow_symlinks=False):
                warnings.append({"path": str(path), "reason": "extended_attributes"})
                continue
            if info.st_size:
                artifacts.append(
                    Artifact(
                        path,
                        owner,
                        expected,
                        info,
                        receipt,
                        receipt_hash,
                        marker,
                        marker_hash,
                        baseline,
                    )
                )

    add_receipt(
        owner / "prepared", owner / "prepared" / "manifest.json", lambda name: name in PREPARED
    )
    for trial in trials:
        receipt = trial / "result.json"
        if not receipt.exists():
            # Planning rejections have an experiment record but no trained artifacts.
            continue
        add_receipt(
            trial,
            receipt,
            lambda name: name in TRIAL or bool(EPOCH.fullmatch(name)),
            completed=True,
        )
    return artifacts


def verify(artifact):
    if hash_file(artifact.marker, artifact.owner)[0] != artifact.marker_hash:
        raise ValueError(f"Completion receipt changed: {artifact.owner}")
    if hash_file(artifact.receipt, artifact.owner)[0] != artifact.receipt_hash:
        raise ValueError(f"Artifact receipt changed: {artifact.receipt}")
    actual, info = hash_file(artifact.path, artifact.owner)
    if actual != artifact.expected or fingerprint(info) != fingerprint(artifact.info):
        raise ValueError(f"Artifact changed since scan: {artifact.path}")
    if hasattr(os, "listxattr") and os.listxattr(artifact.path, follow_symlinks=False):
        raise ValueError(f"Artifact gained extended attributes: {artifact.path}")
    return info


def link_duplicate(source, destination, audit):
    source_info, old = verify(source), verify(destination)
    if source_info.st_dev != old.st_dev or old.st_nlink != 1:
        raise ValueError(f"Destination filesystem/link count changed: {destination.path}")
    if (source.owner / ".run.lock").exists() and source.baseline:
        raise ValueError(f"Baseline source became locked: {source.owner}")
    temporary = destination.path.with_name(f".{destination.path.name}.dedup-{uuid.uuid4().hex}")
    audit(
        {
            "event": "replace_planned",
            "source": str(source.path),
            "destination": str(destination.path),
            "sha256": source.expected,
            "before": inode(old),
            "source_inode": inode(source_info),
            "receipt": str(destination.receipt),
            "receipt_sha256": destination.receipt_hash,
        }
    )
    try:
        os.link(source.path, temporary, follow_symlinks=False)
        digest, linked = hash_file(temporary, destination.owner)
        if digest != source.expected or fingerprint(linked) != fingerprint(source_info):
            raise ValueError(f"Temporary hard link verification failed: {temporary}")
        if fingerprint(regular(destination.path, destination.owner)) != fingerprint(old):
            raise ValueError(f"Destination changed before replacement: {destination.path}")
        os.replace(temporary, destination.path)
        directory = os.open(destination.path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        digest, after = hash_file(destination.path, destination.owner)
        if digest != destination.expected or (after.st_dev, after.st_ino) != (
            source_info.st_dev,
            source_info.st_ino,
        ):
            raise ValueError(f"Post-replacement verification failed: {destination.path}")
        audit(
            {
                "event": "replaced",
                "source": str(source.path),
                "destination": str(destination.path),
                "sha256": digest,
                "before": inode(old),
                "after": inode(after),
                "replaced_allocated_bytes": old.st_blocks * 512,
            }
        )
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root",
        type=Path,
        action="append",
        required=True,
        help="Study or completed run; repeatable.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        action="append",
        default=[],
        help="Completed baseline directory; read-only canonical source.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Replace verified duplicates; default is read-only dry run.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="New JSONL audit path outside run/baseline directories; required with --execute.",
    )
    args = parser.parse_args(argv)
    if args.execute and args.manifest is None:
        parser.error("--execute requires a new --manifest path")
    roots = sorted({p.resolve(strict=True) for p in args.root})
    baselines = sorted({p.resolve(strict=True) for p in args.baseline})
    runs = discover(roots)
    if set(runs) & set(baselines):
        raise ValueError("A directory cannot be both a search run and source baseline.")
    manifest = args.manifest.absolute() if args.manifest else None
    if manifest:
        if manifest.exists() or manifest.is_symlink():
            raise ValueError(f"Refusing to overwrite audit file: {manifest}")
        parent = manifest.parent.resolve(strict=True)
        manifest = parent / manifest.name
        if any(manifest.is_relative_to(p) for p in runs + baselines):
            raise ValueError("Audit file must be outside every run and baseline directory.")
        if any(
            any((ancestor / name).exists() for name in ("state.json", ".run.lock", "baseline.json"))
            for ancestor in manifest.parents
        ):
            raise ValueError("Audit file must not be inside an active or incomplete run.")
    warnings, artifacts, plans = [], [], []
    with contextlib.ExitStack() as stack:
        stream = stack.enter_context(manifest.open("x")) if manifest else None

        def audit(record):
            record = {"timestamp": now(), **record}
            if stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

        audit(
            {
                "event": "started",
                "execute": args.execute,
                "roots": list(map(str, roots)),
                "baselines": list(map(str, baselines)),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
        )
        try:
            for owner in runs + baselines:
                baseline = owner in baselines
                if (owner / ".run.lock").exists() or (owner / ".run.lock").is_symlink():
                    warnings.append({"path": str(owner), "reason": "existing_run_lock"})
                    continue
                if args.execute and not baseline:
                    try:
                        stack.enter_context(lock_run(owner))
                    except FileExistsError:
                        warnings.append({"path": str(owner), "reason": "run_locked_during_scan"})
                        continue
                artifacts.extend(collect(owner, baseline=baseline, warnings=warnings))
            groups = {}
            for artifact in artifacts:
                groups.setdefault(artifact.group(), []).append(artifact)
            for group in groups.values():
                # Reuse baseline/previously shared inodes before selecting a new canonical.
                group.sort(key=lambda a: (not a.baseline, a.info.st_nlink == 1, str(a.path)))
                source = group[0]
                for destination in group[1:]:
                    if destination.baseline or destination.info.st_nlink != 1:
                        continue
                    if (destination.info.st_dev, destination.info.st_ino) == (
                        source.info.st_dev,
                        source.info.st_ino,
                    ):
                        continue
                    plans.append((source, destination))
            devices = {}
            for _, target in plans:
                devices.setdefault(
                    str(target.info.st_dev),
                    {
                        "path": str(target.owner),
                        "free_bytes_before": shutil.disk_usage(target.owner).free,
                    },
                )
            summary = {
                "mode": "execute" if args.execute else "dry_run",
                "completed_runs_found": len(runs),
                "verified_eligible_files": len(artifacts),
                "duplicate_paths": len(plans),
                "duplicate_logical_bytes": sum(t.info.st_size for _, t in plans),
                "replaceable_allocated_bytes": sum(t.info.st_blocks * 512 for _, t in plans),
                "warnings": warnings,
                "filesystems": devices,
                "space_note": "Allocated bytes are an estimate; shared extents/snapshots and concurrent jobs affect free space.",
            }
            audit(
                {
                    "event": "plan",
                    **summary,
                    "replacements": [
                        {
                            "source": str(s.path),
                            "destination": str(t.path),
                            "sha256": t.expected,
                            "source_inode": inode(s.info),
                            "destination_inode": inode(t.info),
                        }
                        for s, t in plans
                    ],
                }
            )
            if args.execute:
                for source, destination in plans:
                    link_duplicate(source, destination, audit)
                for filesystem in devices.values():
                    filesystem["free_bytes_after"] = shutil.disk_usage(filesystem["path"]).free
            audit({"event": "finished", **summary})
            print(json.dumps(summary, indent=2, sort_keys=True))
        except BaseException as error:
            audit({"event": "failed", "error_type": type(error).__name__, "error": str(error)})
            raise
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"Deduplication stopped: {error}", file=sys.stderr)
        raise SystemExit(1)
