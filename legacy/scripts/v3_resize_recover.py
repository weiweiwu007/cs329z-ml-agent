"""Recover only the two CIFAR seed-1 stages interrupted by the authorized VM resize.

The default performs a read-only inspection. --execute uses the original worker
on its original GPU. A separate evidence directory preserves both physical
invocations. Only the combined logical stage is adopted by the V3 controller.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from rsi_ml.schemas import Recipe, TaskSpec, TrialResult, digest
from rsi_ml.tasks.mlp import _artifact_hashes, file_hash, run_trial, write_json

STOP_SHA = "99a9f62ea82b9eaaf3cc66408ad61220bae2027af9f3281488512825b220206d"
PARTIAL = {
    "B": "runs/cifar100/seed-1/B/round-0002/candidate-001/full",
    "D": "runs/cifar100/seed-1/D/round-0001/candidate-001/promotion",
}
RESTORE_FILES = (
    "checkpoint.pt", "task.json", "recipe.json", "learning_curve.json",
    "initial_state.pt", "initialization.json",
)


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(directory, case, msg):
    require(file_hash(directory / "initial_state.pt") == case["initial_state_sha256"], msg)
    require(read(directory / "initialization.json") == case["initialization"], msg)


def inspect(root, arm):
    import torch

    canonical = root / PARTIAL[arm]
    work = root / "provenance" / "resize-recovery" / arm
    original = work / "interrupted" if (work / "interrupted").exists() else canonical
    stop_file = root / "provenance" / "resize-stop" / "verified-idle.json"
    require(file_hash(stop_file) == STOP_SHA, "Stop receipt differs from the preserved original.")
    boundary = next(row for row in read(stop_file)["interrupted"] if row["stage"] == PARTIAL[arm])
    folder = canonical.parents[2]
    manifest, summary = read(folder / "manifest.json"), read(folder / "summary.json")
    protocol = read(root / "protocol.json")
    require(digest(protocol) == manifest["protocol_hash"], "Protocol changed.")
    require(protocol["study_id"] == "v3-plan-screen-20261123", "Wrong study.")
    cfg = protocol["tasks"]["cifar100"]
    task = TaskSpec.model_validate_json((original / "task.json").read_text())
    recipe = Recipe.model_validate_json((original / "recipe.json").read_text())
    request = read(canonical.parent / (canonical.name + "-request.json"))
    candidate = read(canonical.parents[1] / "plan.json")["candidates"][0]
    prepared = Path(manifest["prepared_dir"])
    stage = read(original / "stage.json")
    require(digest(recipe) == request["recipe_hash"] == candidate["recipe_hash"], "Recipe changed.")
    require(digest(task) == manifest["task_hash"] and recipe.epochs == cfg["full_epochs"] == 100,
            "Task, seed or horizon changed.")
    require(stage["end_epoch"] == 100 and stage["prepared_manifest_sha256"] == file_hash(prepared / "manifest.json"),
            "Prepared data or original stage changed.")
    require(not (original / "result.json").exists(), "Original stage is already settled.")
    require(all(row.get("artifact_dir") != str(canonical.relative_to(folder)) for row in summary["segments"])
            or (canonical / "resize-recovery.json").exists(), "Existing stage already charged.")
    previous = read(root / "provenance" / "resize-stop" / "verified-idle.json")["existing_searches"]
    prior = next(row for row in previous if row["run"] == f"cifar100/seed-1/{arm}")
    require(request["remaining_seconds"] == cfg["budget_seconds"] - prior["charged_completed_segments"],
            "Frozen request and pre-resize spending disagree.")
    ready = (original / "worker_ready").stat().st_mtime
    screen_cost, curve_seconds, checkpoint_epoch = 0.0, 0.0, 0
    if arm == "D":
        screen = canonical.parent / "screen"
        screen_receipt = read(screen / "result.json")
        checkpoint = original / "checkpoint.pt"
        require(file_hash(checkpoint) == boundary["checkpoint_sha256"], "Checkpoint changed.")
        snapshot = torch.load(checkpoint, weights_only=True, map_location="cpu")
        curve = read(original / "learning_curve.json")
        screen_curve = read(screen / "learning_curve.json")
        checkpoint_epoch = boundary["checkpoint_epoch"]
        require(checkpoint_epoch == snapshot["epoch"] == len(curve) == 87, "Wrong resume epoch.")
        require(curve[-1]["step"] == snapshot["step"] == boundary["optimizer_step"] == 30624,
                "Wrong optimizer update.")
        require(snapshot["recipe"] == recipe.model_dump() and snapshot["seed"] == task.seed == 1,
                "Checkpoint recipe or seed changed.")
        require(all(snapshot[k] is not None for k in ("model", "optimizer", "torch_rng", "python_rng", "numpy_rng", "shuffle_rng", "cuda_rng"))
                and len(snapshot["cuda_rng"]) == 1, "Incomplete optimizer or random state.")
        require(file_hash(screen / "result.json") == stage["screen_receipt_sha256"] and
                stage["start_epoch_completed"] == len(screen_curve) == 50 and curve[:50] == screen_curve,
                "Original screen lineage changed.")
        epoch_files = {p.name for p in (original / "epochs").glob("*.outputs.npz")}
        require(epoch_files == {f"epoch-{epoch:04d}.outputs.npz" for epoch in range(51, 88)},
                "Incomplete interrupted validation outputs.")
        require(file_hash(original / "validation_outputs.npz") ==
                file_hash(original / "epochs" / "epoch-0087.outputs.npz"), "Epoch 87 logits differ.")
        commit = checkpoint.stat().st_mtime
        screen_cost = screen_receipt["compute_seconds"]
        curve_seconds = curve[-1]["training_seconds"] - screen_curve[-1]["training_seconds"]
    else:
        require(stage["start_epoch_completed"] == boundary["last_epoch_row"] == 0 and
                not any((original / f).exists() for f in ("checkpoint.pt", "learning_curve.json")),
                "B has a saved epoch; refusing to discard it.")
        commit = (original / "initialization.json").stat().st_mtime
    debit = boundary["elapsed_upper_bound_from_ready_s"]
    require(math.isfinite(debit) and 0 <= commit - ready <= debit, "Invalid clock bounds.")
    tail_limit = min(request["remaining_seconds"], cfg["timeout_seconds"] - screen_cost,
                     task.limits.per_trial_seconds - screen_cost) - debit
    require(tail_limit > 0, "No authorized tail time remains.")
    case = {
        "original_path": PARTIAL[arm], "checkpoint_epoch": checkpoint_epoch,
        "protocol_sha256": file_hash(root / "protocol.json"), "stop_receipt_sha256": STOP_SHA,
        "request_sha256": file_hash(canonical.parent / (canonical.name + "-request.json")),
        "initial_state_sha256": file_hash(original / "initial_state.pt"),
        "initialization": read(original / "initialization.json"), "gpu": manifest["physical_gpu"],
        "uuid": manifest["environment"]["hardware"]["cuda_devices"][0]["uuid"],
        "screen_seconds": screen_cost, "charged_seconds_upper_bound_before_resize": debit,
        "elapsed_ready_to_last_persisted_write_seconds": commit - ready,
        "completed_prefix_training_seconds_from_curve": curve_seconds,
        "remaining_tail_limit_seconds": tail_limit,
    }
    return canonical, original, work, prepared, task, recipe, case


def prepare_bridge(work, original, case):
    """Adapt an interruption checkpoint to the frozen worker's validated resume interface."""
    name = "resume-input-epoch-87"
    complete, staging = work / name, work / (name + ".building")
    if complete.exists():
        return complete
    staging.mkdir()
    for item in RESTORE_FILES:
        os.link(original / item, staging / item)
    stage = {**read(original / "stage.json"), "end_epoch": case["checkpoint_epoch"]}
    write_json(staging / "stage.json", stage)
    write_json(staging / "technical-resume-input.json", {
        "purpose": "Compatibility input for frozen _read_screen; epoch 87 was an interruption, never a screening decision.",
        "selection": "Original round-1 epoch-50 screen and original promotion remain authoritative.",
        "checkpoint_sha256": file_hash(original / "checkpoint.pt"),
        "stop_receipt_sha256": case["stop_receipt_sha256"],
    })
    receipt = TrialResult(status="screened", compute_seconds=case["screen_seconds"],
                          artifact_hashes=_artifact_hashes(staging))
    write_json(staging / "result.json", receipt.model_dump(mode="json"))
    staging.rename(complete)
    return complete


def prepare_admission(root, arm):
    """Save and verify the recovery input, without starting a worker or accessing the GPU."""
    canonical, original, work, prepared, task, recipe, case = inspect(root, arm)
    work.mkdir(parents=True, exist_ok=True)
    receipt = work / "authorized.json"
    record = {
        "action": "recover-cifar-stage-before-controller", "job": f"cifar100-seed1-{arm}", "arm": arm,
        "script_sha256": file_hash(Path(__file__)), "case": case,
        "original_artifact_hashes": _artifact_hashes(original),
    }
    if arm == "D":
        from rsi_ml.tasks.training import _read_screen

        bridge = prepare_bridge(work, original, case)
        snapshot, curve = _read_screen(task, recipe, bridge, prepared)
        require(snapshot["epoch"] == curve[-1]["epoch"] == 87, "Frozen loader rejected interrupted state.")
        record["technical_resume_receipt_sha256"] = file_hash(bridge / "result.json")
    if receipt.exists():
        require(read(receipt) == record, "Prepared admission differs from existing one.")
    else:
        write_json(receipt, record)
    return {"admission_receipt": str(receipt), "sha256": file_hash(receipt),
            "resume_epoch": case["checkpoint_epoch"], "tail_limit_seconds": case["remaining_tail_limit_seconds"]}


def verify_tail_row_files(tail, result):
    for name, expected in result.artifact_hashes.items():
        require(file_hash(tail / name) == expected, f"Tail artifact changed: {name}")


def assemble(canonical, original, work, tail, case, arm):
    raw = TrialResult.model_validate_json((tail / "result.json").read_text())
    require(raw.status in ("completed", "timeout", "failed"), "Unexpected tail result.")
    verify_tail_row_files(tail, raw)
    if (tail / "initialization.json").exists():
        identity(tail, case, "Tail initialization differs from the interrupted stage.")
    physical = read(tail / "stage.json") if (tail / "stage.json").exists() else None
    if physical is not None:
        require(physical["start_epoch_completed"] == case["checkpoint_epoch"], "Unexpected tail start.")
    if raw.status == "completed":
        require(physical is not None and raw.diagnostics["epochs_completed"] == 100, "Wrong full endpoint.")
    prefix_curve = read(original / "learning_curve.json") if arm == "D" else []
    tail_curve = read(tail / "learning_curve.json") if (tail / "learning_curve.json").exists() else []
    if tail_curve:
        require(tail_curve[:len(prefix_curve)] == prefix_curve and
                [r["epoch"] for r in tail_curve] == list(range(1, len(tail_curve) + 1)),
                "Tail lost earlier epochs.")
    combined = work / "combined-stage"
    combined.mkdir()
    for p in tail.rglob("*"):
        rel = p.relative_to(tail)
        if p.is_file() and str(rel) not in {"stage.json", "result.json"}:
            (combined / rel).parent.mkdir(exist_ok=True, parents=True)
            os.link(p, combined / rel)
    # Retain the original logical promotion's 51..87 outputs in addition to the tail's.
    if arm == "D":
        (combined / "epochs").mkdir(exist_ok=True)
        for p in (original / "epochs").iterdir():
            os.link(p, combined / "epochs" / p.name)
        if not tail_curve:
            for name in ("learning_curve.json", "validation_outputs.npz", "checkpoint.pt"):
                if not (combined / name).exists():
                    os.link(original / name, combined / name)
        if raw.status == "completed":
            require({f.name for f in (combined / "epochs").glob("*.outputs.npz")} ==
                    {f"epoch-{n:04d}.outputs.npz" for n in range(51,101)}, "Missing combined epoch outputs.")
    if arm == "B" and raw.status == "completed":
        require({f.name for f in (combined / "epochs").glob("*.outputs.npz")} ==
                {f"epoch-{n:04d}.outputs.npz" for n in range(1,101)}, "Incomplete B outputs.")
    os.link(original / "stage.json", combined / "stage.json")
    write_json(combined / "resize-recovery.json", {
        **case,
        "interrupted_artifacts": os.path.relpath(work / "interrupted", canonical),
        "tail_artifacts": os.path.relpath(tail, canonical),
        "unmodified_tail_receipt_sha256": file_hash(tail / "result.json"),
        "physical_tail_stage": physical,
        "timing": "Conservative original-worker upper bound plus new ready-to-exit charge. Offline downtime excluded.",
        "worker_result": "Raw final invocation; its training_seconds and worker_seconds describe that invocation only.",
        "partial_epoch": "An unfinished epoch has no saved batch state. Its cost is included; its batch order is regenerated from the last saved RNG state.",
    })
    total = case["charged_seconds_upper_bound_before_resize"] + raw.compute_seconds
    result = raw.model_copy(update={
        "compute_seconds": total,
        "training_seconds": case["completed_prefix_training_seconds_from_curve"] + raw.training_seconds,
        "artifact_hashes": _artifact_hashes(combined),
    })
    write_json(combined / "result.json", result.model_dump(mode="json"))
    return combined


def execute(root, arm):
    from rsi_ml.research_runner import _lock
    from rsi_ml.storage import environment

    canonical, original, work, prepared, task, recipe, case = inspect(root, arm)
    gpu = case["gpu"]
    with _lock(root / "locks" / f"gpu-{gpu}.lock"), _lock(root / "locks" / f"cifar100-1-{arm}.lock"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        physical = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid",
                                            "--format=csv,noheader"], text=True).strip().removeprefix("GPU-")
        require(physical == case["uuid"], "Original GPU identity differs.")
        require(environment() == read(canonical.parents[2] / "manifest.json")["environment"],
                "Run environment differs from original.")
        admission = read(work / "authorized.json")
        require(admission["script_sha256"] == file_hash(Path(__file__)) and admission["case"] == case,
                "Admission differs from the recovered inputs or code.")
        require(admission["original_artifact_hashes"] == _artifact_hashes(original),
                "Interrupted artifacts changed after admission.")
        tail, archived, combined = work / "tail", work / "interrupted", work / "combined-stage"
        if (canonical / "resize-recovery.json").exists() and (canonical / "result.json").exists():
            return read(canonical / "resize-recovery.json")
        if not tail.exists():
            bridge = prepare_bridge(work, original, case) if arm == "D" else None
            if bridge is not None:
                require(file_hash(bridge / "result.json") == admission["technical_resume_receipt_sha256"],
                        "Prepared resume input changed after admission.")
            run_trial(task, recipe, prepared, tail, case["remaining_tail_limit_seconds"],
                      stop_after_epoch=recipe.epochs, resume_from=bridge)
        require((tail / "result.json").is_file(), "Unsettled recovery worker; inspect its preserved artifacts.")
        if not (combined / "result.json").exists():
            require(not combined.exists(), "Unsettled aggregation; inspect the preserved directory.")
            assemble(canonical, original, work, tail, case, arm)
        if not archived.exists():
            canonical.rename(archived)
        require(not canonical.exists(), "Publication path unexpectedly populated.")
        combined.rename(canonical)
        return {"arm": arm, "status": read(canonical / "result.json")["status"],
                "charged_seconds": read(canonical / "result.json")["compute_seconds"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=tuple(PARTIAL))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Verify and save input for scheduler admission.")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    study = args.study.resolve()
    if args.execute:
        output = execute(study, args.arm)
    elif args.prepare:
        output = prepare_admission(study, args.arm)
    else:
        output = inspect(study, args.arm)[-1]
    print(json.dumps(output, indent=2))
