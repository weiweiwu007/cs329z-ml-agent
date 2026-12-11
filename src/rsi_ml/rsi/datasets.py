"""Fetch and split the datasets added for the self-improvement study.

Same conventions as rsi_ml.prepare: pinned sources, hashes recorded at download, one recorded
split seed, test rows never used to fit anything. Files are written directly in the formats the
trusted trainers read (CSV for MLP, uint8 NPZ for CNN, JSONL for text).

Split rules (recorded in each manifest):
- OpenML tabular (Helena, Jannis): stratified 60/20/20 of all rows, as for Covertype.
- CIFAR-10, Tiny ImageNet: stratified 90/10 of the official train set; the official labeled
  evaluation set is kept as test.
- GLUE (MNLI, QNLI, QQP, SST-2): official validation set is validation. GLUE test labels are private, so
  10,000 rows are held out of the official train set, stratified, as a labeled test split.
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from rsi_ml import prepare
from rsi_ml.prepare import GLUE_REVISION, SPLIT_SEED, Source, _download, _hf, stratified_indices
from rsi_ml.storage import now, read_json, write_json
from rsi_ml.tasks.mlp import file_hash

GLUE_FILES = {
    # name: (config, {our split: (official split, sha256, bytes)}, text columns, class names)
    "mnli": (
        {
            "train": ("train", "49a4a5508b89b8fed2c6e81d2c47d00f4759050a7048c6cc5d95d31122ced3c1", 52224361),
            "validation": (
                "validation_matched",
                "7f918c09d9c35446b8e8f06a5672f8ab704e2897fecbf52e2e154141f3d7c421",
                1214936,
            ),
        },
        ["premise", "hypothesis"],
        ["entailment", "neutral", "contradiction"],
    ),
    "qnli": (
        {
            "train": ("train", "ebc7cb70a5bbde0b0336c3d51f31bb4df4673e908e8874b090b52169b1365c6c", 17528917),
            "validation": (
                "validation",
                "e69311b81dc65589286091d9905a27617a90436dd215c7a59832fa8f4f336169",
                872062,
            ),
        },
        ["question", "sentence"],
        ["entailment", "not_entailment"],
    ),
    "qqp": (
        {
            "train": ("train", "4d6f02e643f7c36e9a4f7d4971a5ee9bd74063a319452fe6c87850c739774cd7", 33558839),
            "validation": (
                "validation",
                "efd86a539c412d74874ee451573d7bd142f56c47fe36de033b9f367d8bb0fa71",
                3729274,
            ),
        },
        ["question1", "question2"],
        ["not_duplicate", "duplicate"],
    ),
    # Same two files, hashes and sizes as the SST-2 entries of rsi_ml.prepare.SOURCES.
    "sst2": (
        {
            "train": ("train", "66a253e67968acfabcbe49dbe9da964b42ac1c851c40ab760e8c8942efdb3229", 3110468),
            "validation": (
                "validation",
                "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b",
                72819,
            ),
        },
        ["sentence"],
        ["negative", "positive"],
    ),
}
OPENML = {
    # name: (OpenML data id, file id, expected rows, features, classes)
    "helena": (41169, 19335692, 65196, 27, 100),
    "jannis": (41168, 19335691, 83733, 54, 4),
}
GLUE_TEST_ROWS = 10000
_UCI = "https://archive.ics.uci.edu/static/public/"
UCI = {
    # name: (UCI dataset id, URL file name, local file name, bytes, sha256)
    "poker": (
        158,
        "poker+hand.zip",
        "poker-hand.zip",
        6072758,
        "c18333f541b344effb8f446c30f398634d1d045e7b991f3c3399e69af940c4c9",
    ),
    "chess": (
        23,
        "chess+king+rook+vs+king.zip",
        "chess-krk.zip",
        76389,
        "39fc7ec218477c21d61032917d74ddb98d6fdbe3400fdaa6f514fad0b603712f",
    ),
    "connect4": (
        26,
        "connect+4.zip",
        "connect-4.zip",
        399857,
        "81cc51ce1556f1f927bf0d6f3f16f61e277bb8647c5a49426d272b792a30a205",
    ),
    "letter": (
        59,
        "letter+recognition.zip",
        "letter.zip",
        387167,
        "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f",
    ),
}
UCI["poker200k"] = UCI["poker"]
POKER_HANDS = [
    "nothing",
    "one pair",
    "two pairs",
    "three of a kind",
    "straight",
    "flush",
    "full house",
    "four of a kind",
    "straight flush",
    "royal flush",
]
CHESS_DEPTHS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "draw",
]  # fmt: skip


def sources(name: str) -> list[Source]:
    if name in GLUE_FILES:
        return [
            Source(
                f"glue-{name}-{ours}.parquet",
                _hf("dataset", "nyu-mll/glue", GLUE_REVISION, f"{name}/{official}-00000-of-00001.parquet"),
                size,
                sha,
            )
            for ours, (official, sha, size) in GLUE_FILES[name][0].items()
        ]
    if name in OPENML:
        return [
            Source(f"{name}.arff", f"https://openml.org/data/v1/download/{OPENML[name][1]}/{name}.arff")
        ]
    if name in UCI:
        _, remote, local, size, sha = UCI[name]
        return [Source(local, _UCI + f"{UCI[name][0]}/{remote}", size, sha)]
    if name == "cifar10":
        return [
            Source(
                "cifar-10-binary.tar.gz",
                "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
                170052171,
            )
        ]
    if name == "tinyimagenet":
        return [
            Source(
                "tiny-imagenet-200.zip", "https://cs231n.stanford.edu/tiny-imagenet-200.zip", 248100043
            )
        ]
    if name == "bert-tiny":
        return [s for s in prepare.SOURCES if s.name.startswith("bert-tiny")]
    raise ValueError(f"Unknown dataset: {name}")


def _fetch(root: Path, name: str) -> dict[str, Path]:
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    lock_path = root / "sources.lock.json"
    entries = read_json(lock_path)["sources"] if lock_path.exists() else {}
    paths = {}
    for source in sources(name):
        path = _download(source, downloads)
        if source.sha256 and file_hash(path) != source.sha256:
            raise ValueError(f"SHA-256 mismatch for {source.name}.")
        entries[source.name] = {
            "url": source.url,
            "bytes": path.stat().st_size,
            "sha256": file_hash(path),
        }
        paths[source.name] = path
    write_json(lock_path, {"fetched": now(), "sources": entries})
    return paths


def _manifest(root: Path, name: str, files: dict[str, Path], **fields) -> dict:
    manifest = {
        "identity": name,
        "selection_seed": SPLIT_SEED,
        "splits": {
            split: {"path": str(path.resolve()), "sha256": file_hash(path), "rows": fields["rows"][split]}
            for split, path in files.items()
        },
        "prepared": now(),
        **{key: value for key, value in fields.items() if key != "rows"},
    }
    write_json(root / "selected" / name / "manifest.json", manifest)
    return manifest


def _arff(path: Path) -> tuple[list[str], list[list[str]]]:
    names, rows, in_data = [], [], False
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if in_data:
                rows.append(line.split(","))
            elif line.lower().startswith("@attribute"):
                names.append(line.split()[1].strip("'\""))
            elif line.lower().startswith("@data"):
                in_data = True
    return names, rows


def build_openml(root: Path, name: str) -> dict:
    data_id, _, expected_rows, features, classes = OPENML[name]
    source = _fetch(root, name)[f"{name}.arff"]
    names, rows = _arff(source)
    if len(rows) != expected_rows or len(names) != features + 1 or "class" not in names:
        raise ValueError(f"{name}: unexpected ARFF shape {len(rows)} x {len(names)}.")
    position = names.index("class")
    if any(len(row) != len(names) or "?" in row for row in rows):
        raise ValueError(f"{name}: ragged rows or missing values.")
    raw = [row[position].strip("'\"") for row in rows]
    order = sorted(set(raw), key=lambda value: (len(value), value))
    if len(order) != classes:
        raise ValueError(f"{name}: expected {classes} classes, found {len(order)}.")
    labels = np.asarray([order.index(value) for value in raw])
    columns = [n for n in names if n != "class"]
    keep = [i for i in range(len(names)) if i != position]
    splits = stratified_indices(labels, {"train": 0.6, "validation": 0.2, "test": 0.2}, SPLIT_SEED)
    output = root / "selected" / name
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, indices in splits.items():
        files[split] = output / f"{split}.csv"
        with files[split].open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([*columns, "label"])
            for i in indices:
                writer.writerow([*[rows[i][j] for j in keep], int(labels[i])])
    write_json(output / "indices.json", splits)
    return _manifest(
        root,
        name,
        files,
        rows={split: len(indices) for split, indices in splits.items()},
        kind="numeric_csv",
        revision=f"OpenML data id {data_id}, version 1, ARFF sha256:{file_hash(source)}",
        selection_rule="stratified 60/20/20 of all rows; class labels renumbered from 0 in sorted order",
        input_dim=features,
        num_classes=classes,
        class_order=order,
    )


def _write_table(root, name, columns, x, labels, splits, **fields) -> dict:
    """Numeric feature rows and integer labels, written as the CSV files the MLP trainer reads."""
    output = root / "selected" / name
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, indices in splits.items():
        files[split] = output / f"{split}.csv"
        with files[split].open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([*columns, "label"])
            for i in indices:
                writer.writerow([*x[i].tolist(), int(labels[i])])
    write_json(output / "indices.json", splits)
    return _manifest(
        root,
        name,
        files,
        rows={split: len(indices) for split, indices in splits.items()},
        kind="numeric_csv",
        input_dim=len(columns),
        **fields,
    )


def _uci_revision(name: str, archive: Path) -> str:
    return f"UCI ML Repository dataset {UCI[name][0]}, {archive.name} sha256:{file_hash(archive)}"


def build_poker(root: Path, name: str) -> dict:
    """poker: the official 25,010-row training file is train. poker200k: 200,000 rows of all."""
    archive_path = _fetch(root, name)["poker-hand.zip"]
    with zipfile.ZipFile(archive_path) as archive:
        official_train = np.loadtxt(
            io.BytesIO(archive.read("poker-hand-training-true.data")), delimiter=",", dtype=np.int64
        )
        official_test = np.loadtxt(
            io.BytesIO(archive.read("poker-hand-testing.data")), delimiter=",", dtype=np.int64
        )
    if official_train.shape != (25010, 11) or official_test.shape != (1000000, 11):
        raise ValueError("Unexpected Poker Hand file shapes.")
    everything = np.concatenate([official_train, official_test])
    labels = everything[:, 10]
    if name == "poker":
        pool = stratified_indices(official_test[:, 10], {"validation": 0.1, "test": 0.9}, SPLIT_SEED)
        splits = {
            "train": list(range(25010)),
            "validation": [25010 + i for i in pool["validation"]],
            "test": [25010 + i for i in pool["test"]],
        }
        rule = (
            "official training file (25,010 hands) is train; the official 1,000,000-hand test "
            "file is split stratified into 100,000 validation and 900,000 test hands"
        )
    else:
        total = len(labels)
        fractions = {"train": 200000 / total, "validation": 100000 / total}
        fractions["test"] = 1 - sum(fractions.values())
        splits = stratified_indices(labels, fractions, SPLIT_SEED)
        rule = (
            "official training and test files concatenated in that order; stratified split into "
            "about 200,000 train, 100,000 validation and the rest test"
        )
    columns = [f"{kind}{card}" for card in range(1, 6) for kind in ("suit", "rank")]
    return _write_table(
        root,
        name,
        columns,
        everything[:, :10],
        labels,
        splits,
        revision=_uci_revision(name, archive_path),
        selection_rule=rule,
        num_classes=10,
        class_names=POKER_HANDS,
    )


def build_chess(root: Path) -> dict:
    archive_path = _fetch(root, "chess")["chess-krk.zip"]
    with zipfile.ZipFile(archive_path) as archive:
        lines = archive.read("krkopt.data").decode().split()
    rows = [line.split(",") for line in lines if line]
    if len(rows) != 28056 or any(len(row) != 7 for row in rows):
        raise ValueError("Unexpected chess endgame file shape.")
    files = "abcdefgh"
    x = np.asarray(
        [[files.index(r[0]) + 1, int(r[1]), files.index(r[2]) + 1, int(r[3]), files.index(r[4]) + 1, int(r[5])] for r in rows],
        dtype=np.int64,
    )
    labels = np.asarray([CHESS_DEPTHS.index(row[6]) for row in rows])
    splits = stratified_indices(labels, {"train": 0.6, "validation": 0.2, "test": 0.2}, SPLIT_SEED)
    columns = [
        "white_king_file", "white_king_rank", "white_rook_file", "white_rook_rank",
        "black_king_file", "black_king_rank",
    ]  # fmt: skip
    return _write_table(
        root,
        "chess",
        columns,
        x,
        labels,
        splits,
        revision=_uci_revision("chess", archive_path),
        selection_rule="stratified 60/20/20 of all rows; files a-h coded 1-8; "
        "classes are moves to checkmate (0 to 16) then draw",
        num_classes=18,
        class_names=CHESS_DEPTHS,
    )


def build_connect4(root: Path) -> dict:
    import subprocess

    archive_path = _fetch(root, "connect4")["connect-4.zip"]
    with zipfile.ZipFile(archive_path) as archive:
        packed = archive.read("connect-4.data.Z")
    # The file is Unix `compress` (LZW) data, which gzip can read and Python's library cannot.
    text = subprocess.run(["gzip", "-dc"], input=packed, capture_output=True, check=True).stdout
    rows = [line.split(",") for line in text.decode().split() if line]
    if len(rows) != 67557 or any(len(row) != 43 for row in rows):
        raise ValueError("Unexpected Connect Four file shape.")
    cell = {"x": 1, "o": -1, "b": 0}
    outcome = ["loss", "draw", "win"]
    x = np.asarray([[cell[value] for value in row[:42]] for row in rows], dtype=np.int64)
    labels = np.asarray([outcome.index(row[42]) for row in rows])
    splits = stratified_indices(labels, {"train": 0.6, "validation": 0.2, "test": 0.2}, SPLIT_SEED)
    columns = [f"{column}{row}" for column in "abcdefg" for row in range(1, 7)]
    return _write_table(
        root,
        "connect4",
        columns,
        x,
        labels,
        splits,
        revision=_uci_revision("connect4", archive_path),
        selection_rule="stratified 60/20/20 of all rows; cells coded x=1 (first player), o=-1, "
        "blank=0; outcome is for the first player",
        num_classes=3,
        class_names=outcome,
    )


def build_letter(root: Path) -> dict:
    archive_path = _fetch(root, "letter")["letter.zip"]
    with zipfile.ZipFile(archive_path) as archive:
        lines = archive.read("letter-recognition.data").decode().split()
    rows = [line.split(",") for line in lines if line]
    if len(rows) != 20000 or any(len(row) != 17 for row in rows):
        raise ValueError("Unexpected letter recognition file shape.")
    letters = [chr(ord("A") + i) for i in range(26)]
    x = np.asarray([[int(value) for value in row[1:]] for row in rows], dtype=np.int64)
    labels = np.asarray([letters.index(row[0]) for row in rows])
    splits = stratified_indices(labels, {"train": 0.6, "validation": 0.2, "test": 0.2}, SPLIT_SEED)
    return _write_table(
        root,
        "letter",
        [f"measure{i}" for i in range(1, 17)],
        x,
        labels,
        splits,
        revision=_uci_revision("letter", archive_path),
        selection_rule="stratified 60/20/20 of all rows; letters A-Z coded 0-25",
        num_classes=26,
        class_names=letters,
    )


def _image_stats(images: np.ndarray) -> tuple[list[float], list[float]]:
    scaled = images.astype(np.float64) / 255.0
    return scaled.mean(axis=(0, 2, 3)).tolist(), scaled.std(axis=(0, 2, 3)).tolist()


def _write_images(root, name, source_sha, train_x, train_y, test_x, test_y, **fields) -> dict:
    """Stratified 90/10 of the official train set; the official evaluation set is test."""
    splits = stratified_indices(train_y, {"train": 0.9, "validation": 0.1}, SPLIT_SEED)
    output = root / "selected" / name
    output.mkdir(parents=True, exist_ok=False)
    files, rows = {}, {}
    parts = {
        "train": (train_x[splits["train"]], train_y[splits["train"]], "train", splits["train"]),
        "validation": (
            train_x[splits["validation"]],
            train_y[splits["validation"]],
            "train",
            splits["validation"],
        ),
        "test": (test_x, test_y, "test", list(range(len(test_y)))),
    }
    for split, (x, y, origin, indices) in parts.items():
        files[split] = output / f"{split}.npz"
        np.savez(
            files[split],
            images=np.ascontiguousarray(x, dtype=np.uint8),
            labels=y.astype(np.int64),
            row_id=np.asarray([f"{source_sha}:{origin}:{i}" for i in indices]),
        )
        rows[split] = len(indices)
    write_json(output / "indices.json", splits)
    mean, std = _image_stats(parts["train"][0])
    return _manifest(
        root,
        name,
        files,
        rows=rows,
        kind="image_npz",
        selection_rule="stratified 90/10 of the official train set; official labeled evaluation set is test",
        image_mean=mean,
        image_std=std,
        normalization_fitted_on="selected train split only",
        **fields,
    )


def build_cifar10(root: Path) -> dict:
    archive_path = _fetch(root, "cifar10")["cifar-10-binary.tar.gz"]
    with tarfile.open(archive_path) as archive:

        def records(member: str) -> np.ndarray:
            data = archive.extractfile(f"cifar-10-batches-bin/{member}").read()
            return np.frombuffer(data, dtype=np.uint8).reshape(-1, 3073)

        train = np.concatenate([records(f"data_batch_{i}.bin") for i in range(1, 6)])
        test = records("test_batch.bin")
        names = archive.extractfile("cifar-10-batches-bin/batches.meta.txt").read().decode().split()
    if train.shape[0] != 50000 or test.shape[0] != 10000 or len(names) != 10:
        raise ValueError("Unexpected CIFAR-10 archive contents.")
    return _write_images(
        root,
        "cifar10",
        file_hash(archive_path),
        train[:, 1:].reshape(-1, 3, 32, 32),
        train[:, 0].astype(np.int64),
        test[:, 1:].reshape(-1, 3, 32, 32),
        test[:, 0].astype(np.int64),
        revision="cs.toronto.edu/~kriz/cifar-10-binary.tar.gz sha256:" + file_hash(archive_path),
        input_dim=3072,
        num_classes=10,
        class_names=names,
    )


def build_tinyimagenet(root: Path, shrink: bool = False) -> dict:
    """shrink=True writes `tinyimagenet32`: every image averaged over 2x2 pixel blocks to 32x32."""
    from PIL import Image

    archive_path = _fetch(root, "tinyimagenet")["tiny-imagenet-200.zip"]
    base = "tiny-imagenet-200"

    def decode(archive, member: str) -> np.ndarray:
        image = Image.open(io.BytesIO(archive.read(member))).convert("RGB")
        array = np.asarray(image, dtype=np.uint8)
        if array.shape != (64, 64, 3):
            raise ValueError(f"Unexpected image shape in {member}: {array.shape}")
        return array.transpose(2, 0, 1)

    with zipfile.ZipFile(archive_path) as archive:
        wnids = sorted(archive.read(f"{base}/wnids.txt").decode().split())
        if len(wnids) != 200:
            raise ValueError("Tiny ImageNet needs 200 classes.")
        index = {wnid: i for i, wnid in enumerate(wnids)}
        members = sorted(
            n for n in archive.namelist() if n.startswith(f"{base}/train/") and n.endswith(".JPEG")
        )
        if len(members) != 100000:
            raise ValueError(f"Expected 100000 training images, found {len(members)}.")
        train_x = np.stack([decode(archive, member) for member in members])
        train_y = np.asarray([index[member.split("/")[2]] for member in members], dtype=np.int64)
        annotations = archive.read(f"{base}/val/val_annotations.txt").decode().splitlines()
        pairs = sorted(line.split("\t")[:2] for line in annotations if line.strip())
        if len(pairs) != 10000:
            raise ValueError("Expected 10000 labeled evaluation images.")
        test_x = np.stack([decode(archive, f"{base}/val/images/{name}") for name, _ in pairs])
        test_y = np.asarray([index[wnid] for _, wnid in pairs], dtype=np.int64)
    side, extra = 64, {}
    if shrink:

        def pool(images: np.ndarray) -> np.ndarray:
            blocks = images.reshape(len(images), 3, 32, 2, 32, 2).astype(np.float32)
            return np.rint(blocks.mean(axis=(3, 5))).astype(np.uint8)

        train_x, test_x, side = pool(train_x), pool(test_x), 32
        extra = {"resize": "each 64x64 image averaged over 2x2 pixel blocks, rounded to uint8"}
    return _write_images(
        root,
        "tinyimagenet32" if shrink else "tinyimagenet",
        file_hash(archive_path),
        train_x,
        train_y,
        test_x,
        test_y,
        revision="cs231n.stanford.edu/tiny-imagenet-200.zip sha256:" + file_hash(archive_path),
        input_dim=3 * side * side,
        num_classes=200,
        class_order=wnids,
        image_order="train: sorted archive member names; test: sorted official val file names",
        **extra,
    )


def build_glue(root: Path, name: str) -> dict:
    from pyarrow import parquet

    _, columns, class_names = GLUE_FILES[name]
    paths = _fetch(root, name)
    tables = {
        split: parquet.read_table(paths[f"glue-{name}-{split}.parquet"]).to_pylist()
        for split in ("train", "validation")
    }
    for split, table in tables.items():
        if any(row["label"] not in range(len(class_names)) for row in table):
            raise ValueError(f"{name} {split}: labels outside the public classes.")
        if any(not isinstance(row[c], str) for row in table for c in columns):
            raise ValueError(f"{name} {split}: non-text value.")
    labels = np.asarray([row["label"] for row in tables["train"]])
    fraction = GLUE_TEST_ROWS / len(labels)
    held = stratified_indices(labels, {"test": fraction, "train": 1 - fraction}, SPLIT_SEED)
    parts = {
        "train": ("train", held["train"]),
        "validation": ("validation", list(range(len(tables["validation"])))),
        "test": ("train", held["test"]),
    }
    output = root / "selected" / name
    output.mkdir(parents=True, exist_ok=False)
    files, rows = {}, {}
    for split, (origin, indices) in parts.items():
        sha = file_hash(paths[f"glue-{name}-{origin}.parquet"])
        files[split] = output / f"{split}.jsonl"
        with files[split].open("w", encoding="utf-8") as stream:
            for i in indices:
                row = tables[origin][i]
                record = {c: row[c] for c in columns}
                record.update(label=int(row["label"]), row_id=f"{sha}:{i}")
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        rows[split] = len(indices)
    write_json(output / "indices.json", held)
    return _manifest(
        root,
        name,
        files,
        rows=rows,
        kind="text_jsonl",
        revision=f"nyu-mll/glue@{GLUE_REVISION}",
        selection_rule=(
            "official validation set is validation; "
            f"about {GLUE_TEST_ROWS} rows held out of the official train set, stratified, as test, "
            "because GLUE test labels are private"
        ),
        text_columns=columns,
        num_classes=len(class_names),
        class_names=class_names,
    )


MNLI_SUBSET_ROWS = 100000


def build_mnli100k(root: Path) -> dict:
    """MNLI with a stratified 100,000-row sample of its training split; validation and test kept."""
    base = prepare_dataset(root, "mnli")
    source = {split: Path(entry["path"]) for split, entry in base["splits"].items()}
    lines = source["train"].read_text(encoding="utf-8").splitlines()
    labels = np.asarray([json.loads(line)["label"] for line in lines])
    fraction = MNLI_SUBSET_ROWS / len(labels)
    chosen = sorted(
        stratified_indices(labels, {"train": fraction, "unused": 1 - fraction}, SPLIT_SEED)["train"]
    )
    output = root / "selected" / "mnli100k"
    output.mkdir(parents=True, exist_ok=False)
    files = {split: output / f"{split}.jsonl" for split in source}
    files["train"].write_text("".join(lines[i] + "\n" for i in chosen), encoding="utf-8")
    for split in ("validation", "test"):
        files[split].write_bytes(source[split].read_bytes())
    write_json(output / "indices.json", {"train_rows_of_mnli_train_split": chosen})
    rows = {**{k: v["rows"] for k, v in base["splits"].items()}, "train": len(chosen)}
    return _manifest(
        root,
        "mnli100k",
        files,
        rows=rows,
        kind="text_jsonl",
        revision=base["revision"],
        selection_rule=(
            f"{base['selection_rule']}; train is a stratified sample of {MNLI_SUBSET_ROWS} rows "
            "of that train split"
        ),
        parent={"identity": "mnli", "train_sha256": base["splits"]["train"]["sha256"]},
        text_columns=base["text_columns"],
        num_classes=base["num_classes"],
        class_names=base["class_names"],
    )


COVERTYPE_SUBSET_ROWS = 15000


def build_covertype15k(root: Path) -> dict:
    """Covertype with a stratified 15,000-row sample of its training split; validation and test kept.

    A practice task of the same scale as Letter and Chess, so that what is learned about the
    number of training steps carries over.
    """
    base = prepare_dataset(root, "covertype")
    source = {split: Path(entry["path"]) for split, entry in base["splits"].items()}
    lines = source["train"].read_text(encoding="utf-8").splitlines()
    header, rows = lines[0], lines[1:]
    labels = np.asarray([int(row.rsplit(",", 1)[1]) for row in rows])
    fraction = COVERTYPE_SUBSET_ROWS / len(labels)
    chosen = sorted(
        stratified_indices(labels, {"train": fraction, "unused": 1 - fraction}, SPLIT_SEED)["train"]
    )
    output = root / "selected" / "covertype15k"
    output.mkdir(parents=True, exist_ok=False)
    files = {split: output / f"{split}.csv" for split in source}
    files["train"].write_text(header + "\n" + "".join(rows[i] + "\n" for i in chosen), encoding="utf-8")
    for split in ("validation", "test"):
        files[split].write_bytes(source[split].read_bytes())
    write_json(output / "indices.json", {"train_rows_of_covertype_train_split": chosen})
    counts = {**{k: v["rows"] for k, v in base["splits"].items()}, "train": len(chosen)}
    return _manifest(
        root,
        "covertype15k",
        files,
        rows=counts,
        kind="numeric_csv",
        revision=base["revision"],
        selection_rule=(
            f"{base['selection_rule']}; train is a stratified sample of {COVERTYPE_SUBSET_ROWS} "
            "rows of that train split"
        ),
        parent={"identity": "covertype", "train_sha256": base["splits"]["train"]["sha256"]},
        class_names=base["class_names"],
        normalization=base["normalization"],
        input_dim=54,
        num_classes=7,
    )


def build_bert_tiny(root: Path) -> dict:
    _fetch(root, "bert-tiny")
    return prepare.build_bert_tiny(root)


def prepare_dataset(root: Path, name: str) -> dict:
    """Idempotent: a finished dataset is kept and never overwritten."""
    root = Path(root).resolve()
    manifest = root / "selected" / name / "manifest.json"
    if manifest.exists():
        return read_json(manifest)
    if (root / "selected" / name).exists():
        raise ValueError(f"Incomplete dataset directory: {root / 'selected' / name}")
    if name in ("covertype", "cifar100"):
        return prepare.prepare_all(root, tasks={name})["rows"] and read_json(manifest)
    if name in OPENML:
        return build_openml(root, name)
    if name in GLUE_FILES:
        return build_glue(root, name)
    if name in ("poker", "poker200k"):
        return build_poker(root, name)
    if name == "mnli100k":
        return build_mnli100k(root)
    if name == "covertype15k":
        return build_covertype15k(root)
    if name == "tinyimagenet32":
        return build_tinyimagenet(root, shrink=True)
    builders = {
        "cifar10": build_cifar10,
        "tinyimagenet": build_tinyimagenet,
        "chess": build_chess,
        "connect4": build_connect4,
        "letter": build_letter,
    }
    return builders[name](root)
