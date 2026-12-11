"""Independent, read-only validation audit using stdlib and NumPy only.

Usage on the VM:
    python scripts/verify_research_pilot_outputs_20261119.py STUDY --out NEW_REPORT.json

Selects the best completed experiment using recorded validation scores (earliest
trial breaks a tie), then independently recomputes accuracy and macro-F1 from its
saved FP32 logits. No project imports, models, pickle/checkpoint loading, training,
test-data access, network calls, or API calls. Checkpoint files are hashed as bytes.
The only write is the explicitly requested new audit report.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

DESIGN_VERSION = "v2-search-refinement"
HASH_CACHE: dict[tuple, str] = {}
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def sha256(path):
    path = Path(path)
    before = path.stat()
    key = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    if key not in HASH_CACHE:
        with path.open("rb") as stream:
            value = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        after_key = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        require(key == after_key, f"Artifact changed while hashing: {path}")
        HASH_CACHE[key] = value
    return HASH_CACHE[key]


def local_path(root, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe artifact path.")
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "Artifact path escapes its directory.")
    return path


def verify_hashes(root, hashes):
    require(isinstance(hashes, dict) and hashes, f"Missing artifact hashes: {root}")
    for name, expected in hashes.items():
        require(
            isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
            f"Invalid SHA256 for {name}",
        )
        require(
            sha256(local_path(root, name)) == expected, f"Artifact hash mismatch: {root / name}"
        )
    return len(hashes)


def close(actual, recorded, name):
    require(
        isinstance(recorded, (float, int)) and math.isfinite(recorded), f"Missing/nonfinite {name}"
    )
    require(
        math.isclose(actual, recorded, rel_tol=1e-12, abs_tol=1e-12),
        f"{name} mismatch: recomputed={actual}, recorded={recorded}",
    )


def prepared_labels(run, task):
    """Read only the staged validation labels and IDs, never test files."""
    prepared, dataset = run / "prepared", task["dataset"]
    adapter = task["adapter"]
    if adapter in {"mlp_classification", "cifar100_classification"}:
        with np.load(prepared / "validation.npz", allow_pickle=False) as data:
            label_key = "y" if adapter == "mlp_classification" else "labels"
            labels, row_ids = data[label_key].copy(), data["row_id"].copy()
    elif adapter == "text_classification":
        rows = [
            json.loads(line)
            for line in (prepared / "validation.jsonl").read_text().split("\n")
            if line.strip()
        ]
        labels = np.asarray([row[dataset["label_column"]] for row in rows], dtype=np.int64)
        row_ids = np.asarray([row["row_id"] for row in rows])
    else:
        raise ValueError(f"Unsupported validation adapter: {adapter}")
    require(
        labels.shape == (dataset["validation_rows"],) and labels.dtype == np.int64,
        "Prepared validation labels must be int64 [N].",
    )
    require(
        row_ids.shape == labels.shape and row_ids.dtype.kind in "iUS",
        "Prepared validation IDs must be an integer/string vector.",
    )
    require(len(np.unique(row_ids)) == len(row_ids), "Duplicate validation row IDs.")
    require(np.all((labels >= 0) & (labels < dataset["num_classes"])), "Invalid validation labels.")
    source_check = "source path unavailable; prepared hash and recorded provenance checked"
    field = "validation_csv" if adapter == "mlp_classification" else "validation_file"
    source = Path(dataset.get(field) or "__no_source__")
    if source.is_file():
        require(
            sha256(source) == dataset["validation_sha256"],
            "Original validation source hash differs.",
        )
        source_check = "source SHA256 verified"
        if adapter == "mlp_classification":
            with source.open(newline="", encoding="utf-8") as stream:
                original = np.asarray(
                    [int(row[dataset["label_column"]]) for row in csv.DictReader(stream)],
                    dtype=np.int64,
                )
            require(
                np.array_equal(original, labels),
                "Prepared labels differ from original validation CSV.",
            )
            require(
                np.array_equal(row_ids, np.arange(len(labels), dtype=np.int64)),
                "MLP validation row IDs differ from CSV order.",
            )
            source_check += "; labels and row order verified"
    return labels, row_ids, source_check


def metrics_from_outputs(path, labels, row_ids, classes, epochs):
    with np.load(path, allow_pickle=False) as data:
        require(
            set(data.files) == {"logits", "labels", "row_id", "epoch"},
            "Unexpected validation-output NPZ schema.",
        )
        logits = data["logits"]
        require(
            logits.dtype == np.float32 and logits.shape == (len(labels), classes),
            "Raw logits must be float32 [N,C].",
        )
        require(np.isfinite(logits).all(), "Nonfinite saved logits.")
        require(
            data["labels"].dtype == np.int64 and np.array_equal(data["labels"], labels),
            "Saved output labels differ from prepared validation labels.",
        )
        require(
            data["row_id"].dtype == row_ids.dtype and np.array_equal(data["row_id"], row_ids),
            "Saved output IDs differ from prepared validation IDs.",
        )
        require(
            data["epoch"].shape == ()
            and data["epoch"].dtype == np.int64
            and int(data["epoch"]) == epochs,
            "Output epoch differs from the completed recipe.",
        )
        predictions = logits.argmax(axis=1)
    # Independently derive each class F1 from a confusion matrix, without using
    # the project's classification_metrics implementation or stored predictions.
    confusion = np.bincount(labels * classes + predictions, minlength=classes * classes).reshape(
        classes, classes
    )
    true_positive = np.diag(confusion)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros(classes, dtype=np.float64),
        where=denominator != 0,
    )
    metrics = {"accuracy": float(np.mean(predictions == labels)), "macro_f1": float(f1.mean())}
    if classes == 2:
        metrics["f1"] = float(f1[1])
    return metrics, {
        "logits_shape": [len(labels), classes],
        "logits_dtype": "float32",
        "labels_dtype": "int64",
        "row_id_dtype": str(row_ids.dtype),
        "epoch": epochs,
    }


def audit_run(study, task_id, seed, arm):
    run = study / "runs" / task_id / f"seed-{seed}" / arm
    if not (run / "summary.json").exists():
        return {"task": task_id, "seed": seed, "arm": arm, "status": "unfinished"}
    task, policy = read_json(run / "task.json"), read_json(run / "policy.json")
    manifest, state = read_json(run / "manifest.json"), read_json(run / "state.json")
    summary, research = read_json(run / "summary.json"), read_json(run / "research_summary.json")
    require(
        all(item.get("design_version") == DESIGN_VERSION for item in (manifest, state, research)),
        "Run is not V2.",
    )
    require(state["next_node"] == "done", "Summary exists for an unfinished graph.")
    require(summary["stop_reason"] == state["stop_reason"], "Summary/state stop reasons differ.")
    require(
        task["task_id"] == task_id and task["seed"] == seed, "Task/seed directory identity differs."
    )
    require(
        task == read_json(study / "tasks/agents" / task_id / f"seed-{seed}.json"),
        "Task differs from frozen study.",
    )
    require(policy == read_json(study / "policy.json"), "Policy differs from frozen study.")
    require(
        digest(task) == manifest["task_hash"] == summary["task_hash"],
        "Task hash provenance differs.",
    )
    require(
        digest(policy) == manifest["policy_hash"] == summary["policy_hash"],
        "Policy hash provenance differs.",
    )
    require(
        digest(manifest["backend"])
        == manifest["backend_fingerprint"]
        == summary["backend_fingerprint"],
        "Backend fingerprint differs.",
    )
    comparable = copy.deepcopy(manifest["environment"])
    devices = comparable["hardware"].pop("cuda_devices", [])
    comparable["hardware"]["cuda_models"] = sorted(
        {f"{item['name']}|{item['memory']}" for item in devices}
    )
    require(
        digest(comparable) == manifest["execution_fingerprint"] == summary["execution_fingerprint"],
        "Recorded environment/source fingerprint differs.",
    )
    require(manifest["environment"]["source_hashes"], "Missing recorded source hashes.")
    require(
        research["summary_sha256"] == sha256(run / "summary.json"),
        "Research completion receipt hash differs.",
    )
    require((summary["backend"] == "random") == (arm == "random"), "Random/agent identity differs.")
    require(summary["variant"] == ("A" if arm == "random" else arm), "Variant identity differs.")
    records = state["experiments"]
    ids = [record["trial_id"] for record in records]
    require(
        len(ids) == len(set(ids))
        and ids == summary["trial_ids"]
        and len(ids) == summary["total_trials"],
        "Trial identities/counts differ.",
    )
    require(state["usage"] == summary["usage"], "Summary/state API accounting differs.")
    close(
        sum(record["result"]["compute_seconds"] for record in records)
        + state["diagnostic_seconds"],
        summary["total_compute_seconds"],
        "charged compute",
    )
    completed = [record for record in records if record["result"]["status"] == "completed"]
    require(completed, "No completed experiment is available.")
    metric = task["metric"]
    best = max(completed, key=lambda record: record["result"]["metrics"][metric])
    trial = local_path(run / "trials", best["trial_id"])
    result = read_json(trial / "result.json")
    require(result == best["result"], "Selected result.json differs from saved experiment result.")
    require(
        read_json(trial / "experiment.json") == best, "Selected experiment.json differs from state."
    )
    recipe = read_json(trial / "recipe.json")
    require(recipe == best["recipe"], "Selected recipe differs from state.")
    require(
        {
            "validation_outputs.npz",
            "recipe.json",
            "learning_curve.json",
            "checkpoint.pt",
            "task.json",
        }
        <= set(result["artifact_hashes"]),
        "Selected trial lacks required artifact coverage.",
    )
    trial_count = verify_hashes(trial, result["artifact_hashes"])
    prepared = read_json(run / "prepared/manifest.json")
    prepared_count = verify_hashes(run / "prepared", prepared["artifact_hashes"])
    require(prepared["task_hash"] == digest(task), "Prepared data task hash differs.")
    require(
        prepared["starting_model_hash"]
        == manifest["prepared"]["starting_model_hash"]
        == summary["starting_model_hash"],
        "Initial-weight provenance differs.",
    )
    require(
        prepared["dataset_hash"] == manifest["prepared"]["dataset_hash"] == summary["dataset_hash"],
        "Prepared dataset provenance differs.",
    )
    labels, row_ids, source_check = prepared_labels(run, task)
    metrics, tensor = metrics_from_outputs(
        trial / "validation_outputs.npz",
        labels,
        row_ids,
        task["dataset"]["num_classes"],
        recipe["epochs"],
    )
    curve = read_json(trial / "learning_curve.json")
    require(
        len(curve) == recipe["epochs"] and curve[-1]["epoch"] == recipe["epochs"],
        "Completed learning curve/recipe length differs.",
    )
    for name, value in metrics.items():
        close(value, result["metrics"].get(name), name)
        close(value, curve[-1].get(name), f"final curve {name}")
    close(metrics[metric], summary["best_score"], "summary best score")
    if task.get("artifact_policy", {}).get("retain_epoch_logits"):
        final_epoch = f"epochs/epoch-{recipe['epochs']:04d}.outputs.npz"
        require(
            result["artifact_hashes"].get(final_epoch)
            == result["artifact_hashes"]["validation_outputs.npz"],
            "Final epoch output differs from selected validation output.",
        )
    return {
        "task": task_id,
        "seed": seed,
        "arm": arm,
        "status": "verified",
        "best_trial": best["trial_id"],
        "selection": "highest recorded validation score; earliest tie",
        "metrics_recomputed": metrics,
        "recorded_metrics": {name: result["metrics"][name] for name in metrics},
        "raw_output": tensor,
        "validation_source_check": source_check,
        "trial_artifact_hashes_verified": trial_count,
        "prepared_artifact_hashes_verified": prepared_count,
        "raw_output_sha256": result["artifact_hashes"]["validation_outputs.npz"],
        "summary_sha256": sha256(run / "summary.json"),
        "manifest_sha256": sha256(run / "manifest.json"),
        "execution_fingerprint": manifest["execution_fingerprint"],
        "starting_model_hash": summary["starting_model_hash"],
        "dataset_hash": summary["dataset_hash"],
    }


def audit(study):
    metadata, build = read_json(study / "study.json"), read_json(study / "build_manifest.json")
    require(
        metadata.get("design_version") == build.get("design_version") == DESIGN_VERSION,
        "Study build is not V2.",
    )
    require(sha256(study / "study.json") == build["study_sha256"], "Study metadata hash differs.")
    verify_hashes(study, metadata["built_hashes"])
    protocol = read_json(study / "protocol.json")
    require(protocol.get("design_version") == DESIGN_VERSION, "Protocol is not V2.")
    rows = []
    for task_id in metadata["task_order"]:
        for seed in metadata["tasks"][task_id]["seeds"]:
            for arm in metadata["arms"]:
                try:
                    row = audit_run(study, task_id, seed, arm)
                except ERRORS as error:
                    row = {
                        "task": task_id,
                        "seed": seed,
                        "arm": arm,
                        "status": "failed",
                        "error": f"{type(error).__name__}: {error}",
                    }
                rows.append(row)
    verified = [row for row in rows if row["status"] == "verified"]
    return {
        "schema": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "study": str(study),
        "design_version": DESIGN_VERSION,
        "expected_runs": len(rows),
        "verified_runs": len(verified),
        "failed_runs": sum(row["status"] == "failed" for row in rows),
        "unfinished_runs": sum(row["status"] == "unfinished" for row in rows),
        "status": "verified" if len(verified) == len(rows) and rows else "incomplete_or_failed",
        "study_sha256": sha256(study / "study.json"),
        "protocol_sha256": sha256(study / "protocol.json"),
        "method": "Independent confusion-matrix metrics from saved pre-softmax validation logits; no project imports.",
        "scope": "Best completed experiment per run; all selected-trial and prepared artifact hashes. Other candidates' logits are not re-scored.",
        "limitations": "Hashes establish recorded-byte integrity, not independent provenance attestation. Model tensors/RNG are not deserialized; no test data are opened.",
        "runs": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.out.resolve()
    require(not output.exists(), "Refusing to overwrite an existing audit report.")
    try:
        report = audit(args.study.resolve())
    except ERRORS as error:
        report = {
            "status": "failed",
            "study": str(args.study.resolve()),
            "error": f"{type(error).__name__}: {error}",
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "expected_runs",
                    "verified_runs",
                    "failed_runs",
                    "unfinished_runs",
                )
                if key in report
            }
        )
    )
    return 0 if report["status"] == "verified" else 2


if __name__ == "__main__":
    sys.exit(main())
