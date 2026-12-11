"""Stream sealed V3 arms to a content-addressed gzip store via authenticated SSH.

The remote side reads ordinary files only. Each arm snapshot includes the root
protocol and implementation manifests. External baseline datasets, shared
planning folders and other study-wide logs require their own backup.
"""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MIB = 1024 * 1024


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def metadata(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def readjson(path):
    return json.loads(path.read_bytes())


def sha(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root, name):
    p = root / name
    check(
        isinstance(name, str)
        and Path(name).as_posix() == name
        and p.is_relative_to(root)
        and not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and name not in ("", "."),
        f"Invalid relative path: {name}",
    )
    check(p.resolve() == p, f"Refusing symbolic links: {p}")
    return p


def send(root, arm):
    root = root.resolve(strict=True)
    check(re.fullmatch(r"[A-Za-z0-9_-]+/seed-\d+/[ABCD]", arm), "Invalid arm identifier.")
    folder = safe_path(root, f"runs/{arm}")
    task, seed, variant = arm.split("/")
    lock = safe_path(root, f"locks/{task}-{int(seed[5:])}-{variant}.lock")
    check(readjson(folder / "summary.json").get("completed"), "Only a completed arm may be sent.")
    with lock.open("rb") as stream:
        deadline = time.monotonic() + 180
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Completed arm still locked for storage: {arm}")
                time.sleep(2)
        protocol = readjson(safe_path(root, "protocol.json"))
        summary, manifest = [
            readjson(safe_path(root, f"runs/{arm}/{n}.json")) for n in ("summary", "manifest")
        ]
        identity = {
            "task": task,
            "seed": int(seed[5:]),
            "arm": variant,
            "study_id": protocol["study_id"],
            "design_version": "v3-plan-screen",
            "protocol_hash": hashlib.sha256(metadata(protocol)).hexdigest(),
        }
        check(
            protocol["status"] == "approved"
            and protocol["design_version"] == "v3-plan-screen"
            and all(summary[k] == manifest[k] == v for k, v in identity.items())
            and summary["completed"] is True
            and summary["stop_reason"] in ("compute_budget", "plan_exhausted"),
            "Only an unlocked, sealed V3 arm is eligible.",
        )
        paths = [
            root / "protocol.json",
            root / "implementation.json",
            folder,
            *sorted(folder.rglob("*")),
        ]
        directories, files, by_hash, by_inode = [], {}, {}, {}
        for path in paths:
            name = path.relative_to(root).as_posix()
            info = safe_path(root, name).stat()
            if stat.S_ISDIR(info.st_mode):
                directories.append(name)
                continue
            check(stat.S_ISREG(info.st_mode), f"Unsupported archive member: {name}")
            key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            if key not in by_inode:
                with path.open("rb") as src:
                    by_inode[key] = sha(src)
            h = by_inode[key]
            files[name] = {
                "sha256": h,
                "size": info.st_size,
                "mode": stat.S_IMODE(info.st_mode),
                "mtime_ns": info.st_mtime_ns,
            }
            by_hash[h] = path
        # Also compare every stage object against the original training receipt.
        for row in summary["segments"][1:]:
            stage = f"runs/{arm}/{row['artifact_dir']}"
            check(
                re.fullmatch(
                    r"round-\d+/candidate-\d+/(?:screen|full|promotion)", row["artifact_dir"]
                ),
                "Invalid stage directory",
            )
            receipt = readjson(safe_path(root, stage + "/result.json"))
            check(row["status"] == receipt["status"], "Summary and stage receipt disagree")
            for name, h in receipt["artifact_hashes"].items():
                check(
                    files[stage + "/" + name]["sha256"] == h,
                    f"Training receipt mismatch: {stage}/{name}",
                )
        index = {
            "format": "v3-cold-1",
            "arm": arm,
            "study_id": protocol["study_id"],
            "protocol_hash": identity["protocol_hash"],
            "directories": directories,
            "files": files,
        }
        out = sys.stdout.buffer
        out.write(metadata(index) + b"\n")
        out.flush()
        wanted = json.loads(sys.stdin.buffer.readline())
        check(
            isinstance(wanted, list)
            and len(wanted) == len(set(wanted))
            and set(wanted) <= by_hash.keys(),
            "Bad archive object request",
        )
        for h in wanted:
            with by_hash[h].open("rb") as src:
                shutil.copyfileobj(src, out, length=MIB)
        out.flush()


def object_path(store, h):
    check(re.fullmatch("[a-f0-9]{64}", h), "Invalid object hash")
    return safe_path(store, f"objects/{h[:2]}/{h}.gz")


def verify_object(path, h, size):
    with gzip.open(path, "rb") as src:
        actual = sha(src)
        count = src.tell()
    check(actual == h and count == size, f"Damaged archive object: {path}")


def copy_exact(source, destination, size):
    h = hashlib.sha256()
    left = size
    while left:
        block = source.read(min(MIB, left))
        check(block, "Incomplete archive stream")
        destination.write(block)
        h.update(block)
        left -= len(block)
    return h.hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def consume(process, store, arm, reserve):
    store = store.resolve(strict=True)
    index = json.loads(process.stdout.readline())
    check(index["format"] == "v3-cold-1" and index["arm"] == arm, "Wrong incoming snapshot")
    objects = {f["sha256"]: f["size"] for f in index["files"].values()}
    wanted = [h for h in objects if not object_path(store, h).exists()]
    process.stdin.write(metadata(wanted) + b"\n")
    process.stdin.close()
    for h in wanted:
        path = object_path(store, h)
        path.parent.mkdir(parents=True, exist_ok=True)
        # A loose upper bound on gzip framing/deflate growth for incompressible inputs.
        check(
            shutil.disk_usage(store).free >= reserve + 2 * MIB + objects[h] * 1.01,
            "Destination reserve reached. The verified store can be resumed.",
        )
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".incoming-", delete=False
        ) as temp:
            name = Path(temp.name)
        try:
            with name.open("wb") as raw:
                with gzip.GzipFile(
                    filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0
                ) as dest:
                    actual = copy_exact(process.stdout, dest, objects[h])
                raw.flush()
                os.fsync(raw.fileno())
            check(actual == h, "Source bytes changed during transfer")
            os.link(name, path)
            sync_directory(path.parent)
        finally:
            name.unlink(missing_ok=True)
    check(process.stdout.read(1) == b"" and process.wait() == 0, "Remote archive incomplete")
    for h, size in objects.items():
        verify_object(object_path(store, h), h, size)
    index_path = store / "snapshots" / f"{hashlib.sha256(metadata(index)).hexdigest()}.json"
    index_path.parent.mkdir(exist_ok=True)
    encoded = metadata(index) + b"\n"
    if index_path.exists():
        check(index_path.read_bytes() == encoded, "Snapshot hash collision or corruption")
    else:
        with tempfile.NamedTemporaryFile(dir=index_path.parent, delete=False) as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(f.name, index_path)
            sync_directory(index_path.parent)
        finally:
            Path(f.name).unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "snapshot": str(index_path),
                "arm": arm,
                "verified_files": len(index["files"]),
                "verified_unique_objects": len(objects),
                "transferred_unique_objects": len(wanted),
                "transferred_new_compressed_bytes": sum(
                    object_path(store, h).stat().st_size for h in wanted
                ),
            }
        )
    )


def backup(args):
    check(args.reserve_gib >= 0, "Specify a nonnegative destination reserve")
    check(
        re.fullmatch(r"[\w.-]+@[\w.:-]+", args.host)
        and re.fullmatch(r"[\w.:-]+", args.host_key_alias),
        "Invalid SSH destination",
    )
    store = args.store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    command = [
        "ssh",
        "-T",
        "-C",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"HostKeyAlias={args.host_key_alias}",
        args.host,
        shlex.join(
            [
                "nice",
                "-n",
                "15",
                args.python,
                args.remote_script,
                "send",
                "--root",
                str(args.root),
                "--arm",
                args.arm,
            ]
        ),
    ]
    with (store / ".writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                consume(proc, store, args.arm, int(args.reserve_gib * 1024**3))
            finally:
                if proc.poll() is None:
                    proc.kill()


def inspect(args):
    snapshot = args.snapshot.resolve(strict=True)
    index = readjson(snapshot)
    check(
        index["format"] == "v3-cold-1"
        and snapshot.stem == hashlib.sha256(metadata(index)).hexdigest(),
        "Invalid snapshot filename or content",
    )
    store = snapshot.parent.parent
    files = index["files"]
    out = args.dest.resolve() if args.dest else None
    if out:
        out.mkdir(parents=True, exist_ok=False)
        for name in index["directories"]:
            safe_path(out, name).mkdir(parents=True, exist_ok=True)
    seen = set()
    for name, fields in files.items():
        h, size = fields["sha256"], fields["size"]
        src = object_path(store, h)
        if out:
            target = safe_path(out, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as dest, gzip.open(src, "rb") as stream:
                check(
                    copy_exact(stream, dest, size) == h and not stream.read(1),
                    "Invalid restored content",
                )
            target.chmod(fields["mode"])
            os.utime(target, ns=(fields["mtime_ns"], fields["mtime_ns"]))
        elif h not in seen:
            verify_object(src, h, size)
        seen.add(h)
    print(
        json.dumps(
            {
                "verified_files": len(files),
                "verified_unique_objects": len(seen),
                "restored_to": str(out) if out else None,
            }
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    s = sub.add_parser("send")
    b = sub.add_parser("backup")
    for cli in (s, b):
        cli.add_argument("--root", required=True, type=Path)
        cli.add_argument("--arm", required=True)
    for flag in ("--host", "--host-key-alias", "--remote-script", "--python"):
        b.add_argument(flag, required=True)
    b.add_argument("--store", required=True, type=Path)
    b.add_argument("--reserve-gib", required=True, type=float)
    i = sub.add_parser("verify")
    i.add_argument("--snapshot", type=Path, required=True)
    i.add_argument("--dest", type=Path, help="Additionally reconstruct into this new directory.")
    args = p.parse_args()
    if args.op == "send":
        send(args.root, args.arm)
    elif args.op == "backup":
        backup(args)
    else:
        inspect(args)


if __name__ == "__main__":
    main()
