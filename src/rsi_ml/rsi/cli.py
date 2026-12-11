"""Run the self-improvement study's stages on the GPU VM.

  python -m rsi_ml.rsi.cli data    --data DIR [--tasks a,b]
  python -m rsi_ml.rsi.cli start   --data DIR --out DIR --task NAME
  python -m rsi_ml.rsi.cli rollout --data DIR --out DIR --task NAME --seed N --env-file FILE
  python -m rsi_ml.rsi.cli screen  --data DIR --out DIR --env-file FILE [--seeds 1,2,3]
  python -m rsi_ml.rsi.cli report  --out DIR
  python -m rsi_ml.rsi.cli study   --data DIR --out DIR --task NAME --label L --env-file FILE
  python -m rsi_ml.rsi.cli exam    --data DIR --out DIR --task NAME --arm A [--playbook FILE]
  python -m rsi_ml.rsi.cli ablate  --data DIR --out DIR --task NAME --label L --playbook FILE

Everything is resumable: a finished stage is read back, never repeated.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from rsi_ml.storage import environment, now, read_json, write_json
from rsi_ml.tasks.base import InfrastructureFault

from .tasks import ORDER, RUNS_PER_ROLLOUT, TASKS, build_task, task_info

START_SEED = 1
MAX_API_USD = 10.0


def _names(value: str | None) -> list[str]:
    names = value.split(",") if value else ORDER
    unknown = [name for name in names if name not in TASKS]
    if unknown:
        raise SystemExit(f"Unknown tasks: {unknown}")
    return names


def prepare_data(data: Path, names: list[str]) -> None:
    from .datasets import build_bert_tiny, prepare_dataset

    if any(TASKS[name]["adapter"].startswith("text") for name in names):
        if not (data / "models" / "bert-tiny.pin.json").exists():
            build_bert_tiny(data)
        print("data bert-tiny: ready", flush=True)
    for name in names:
        started = time.monotonic()
        manifest = prepare_dataset(data, TASKS[name].get("dataset", name))
        rows = {split: entry["rows"] for split, entry in manifest["splits"].items()}
        print(f"data {name}: {rows} ({time.monotonic() - started:.0f} s)", flush=True)


def wait_for_data(data: Path, name: str, hours: float = 6) -> None:
    """The data job runs beside the queue. Wait for this task's files instead of racing it."""
    needed = [data / "selected" / TASKS[name].get("dataset", name) / "manifest.json"]
    if TASKS[name]["adapter"].startswith("text"):
        needed.append(data / "models" / "bert-tiny.pin.json")
    deadline = time.monotonic() + hours * 3600
    while not all(path.exists() for path in needed):
        if time.monotonic() > deadline:
            raise RuntimeError(f"Data for {name} is still missing after {hours} hours.")
        time.sleep(30)


def starting_model(data: Path, out: Path, name: str) -> dict:
    """Train the task's starting model once. Every rollout is told this result."""
    from rsi_ml.tasks.registry import prepare_task

    from .trainer import train

    directory = out / "start" / name
    results_path = directory / "results.json"
    if results_path.exists():
        return read_json(results_path)
    task = build_task(data, name, START_SEED)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "task.json", task.model_dump(mode="json"))
    prepared = out / "prepared" / name / f"seed-{START_SEED}"
    prepare_task(task, prepared)
    trial = directory / "trial"
    if trial.exists():
        trial.rename(directory / f"trial.interrupted-{int(time.time())}")
    results = train(task, task.initial_recipe, prepared, trial, task.limits.per_trial_seconds)
    if results["score"] is None:
        raise RuntimeError(f"Starting model for {name} produced no score: {results['error']}")
    write_json(results_path, results)
    return results


def make_llm(out: Path, env_file: Path):
    from .llm import OpenRouterLLM, load_api_key

    return OpenRouterLLM(
        api_key=load_api_key(env_file), ledger=out / "api-ledger.jsonl", max_usd=MAX_API_USD
    )


def rollout(data: Path, out: Path, name: str, seed: int, llm, arm: str = "barebone") -> dict:
    from rsi_ml.tasks.registry import prepare_task

    from .session import Rollout
    from .trainer import dry_run, train

    start = starting_model(data, out, name)
    task = build_task(data, name, seed)
    prepared = out / "prepared" / name / f"seed-{seed}"
    prepare_task(task, prepared)
    directory = out / "rollouts" / name / f"seed-{seed}" / arm
    session = Rollout(
        task=task,
        info=task_info(name),
        start_results=start,
        directory=directory,
        llm=llm,
        train=lambda recipe, trial: train(
            task, recipe, prepared, trial, task.limits.per_trial_seconds
        ),
        dry_run=lambda recipe, where: dry_run(task, recipe, where),
        runs=RUNS_PER_ROLLOUT,
        arm=arm,
    )
    return session.run()


def best_settings(out: Path, name: str) -> tuple[float, dict, str] | None:
    """The highest-scoring barebone run on a task, over every finished seed."""
    best = None
    for path in sorted((out / "rollouts" / name).glob("seed-*/barebone/log.jsonl")):
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            score = entry["results"].get("score")
            if score is not None and (best is None or score > best[0]):
                best = (score, entry["settings"], f"{path.parts[-3]} run {entry['run']}")
    return best


def transfer(data: Path, out: Path, names: list[str]) -> None:
    """Probe, no LLM: train each task once with the best settings another task's agent found.

    It answers one question for task selection: if experience carried over perfectly as raw
    settings, which barebone training run would that first run be worth?
    """
    from rsi_ml.tasks.registry import prepare_task, validate_recipe

    from .statement import recipe_from
    from .trainer import train

    for recipient in names:
        task = build_task(data, recipient, START_SEED)
        prepared = out / "prepared" / recipient / f"seed-{START_SEED}"
        prepare_task(task, prepared)
        for donor in names:
            directory = out / "transfer" / recipient / f"from-{donor}"
            if (directory / "results.json").exists():
                continue
            found = best_settings(out, donor)
            if found is None:
                continue
            donor_score, settings, where = found
            record = {"recipient": recipient, "donor": donor, "donor_run": where,
                      "donor_score": donor_score, "settings": settings}
            try:
                recipe = recipe_from(task, settings)
                validate_recipe(task, recipe)
            except ValueError as error:
                write_json(directory / "results.json", {**record, "score": None, "error": str(error)})
                continue
            trial = directory / "trial"
            if trial.exists():
                trial.rename(directory / f"trial.interrupted-{int(time.time())}")
            results = train(task, recipe, prepared, trial, task.limits.per_trial_seconds)
            write_json(directory / "results.json", {**record, **results})
            score = results["score"]
            shown = "none" if score is None else f"{100 * score:.2f}"
            print(f"transfer {donor} -> {recipient}: {shown} ({results['status']})", flush=True)


def noise(
    data: Path, out: Path, names: list[str], seeds: list[int],
    label: str | None = None, override: dict | None = None,
) -> None:
    """Probe, no LLM: retrain each task's best barebone settings under other training seeds.

    The spread of these scores is the noise a target score has to clear.
    """
    from rsi_ml.tasks.registry import prepare_task

    from .statement import recipe_from
    from .trainer import train

    for name in names:
        found = best_settings(out, name)
        if found is None:
            continue
        found_score, settings, where = found
        settings = {**settings, **(override or {})}
        for seed in seeds:
            directory = out / "noise" / name / (label or "") / f"seed-{seed}"
            if (directory / "results.json").exists():
                continue
            task = build_task(data, name, seed)
            prepared = out / "prepared" / name / f"seed-{seed}"
            prepare_task(task, prepared)
            trial = directory / "trial"
            if trial.exists():
                trial.rename(directory / f"trial.interrupted-{int(time.time())}")
            results = train(
                task, recipe_from(task, settings), prepared, trial, task.limits.per_trial_seconds
            )
            write_json(
                directory / "results.json",
                {"task": name, "seed": seed, "settings_from": where, "found_score": found_score,
                 "override": override or {}, "settings": settings, **results},
            )
            score = results["score"]
            shown = "none" if score is None else f"{100 * score:.2f}"
            print(
                f"noise {name} {label or ''} seed {seed}: {shown} ({results['status']}, "
                f"{results['epochs_completed']} epochs, {results['gpu_seconds']:.0f} s; "
                f"found {100 * found_score:.2f} at {where})",
                flush=True,
            )


def headroom(data: Path, out: Path, names: list[str], label: str, override: dict) -> None:
    """Probe, no LLM: each task's best barebone settings with a few values replaced, seed 1.

    Used only to learn how far above the barebone agent's best score a task can go.
    """
    from rsi_ml.tasks.registry import prepare_task, validate_recipe

    from .statement import recipe_from
    from .trainer import train

    for name in names:
        found = best_settings(out, name)
        directory = out / "headroom" / name / label
        if found is None or (directory / "results.json").exists():
            continue
        found_score, settings, where = found
        settings = {**settings, **override}
        task = build_task(data, name, START_SEED)
        prepared = out / "prepared" / name / f"seed-{START_SEED}"
        prepare_task(task, prepared)
        recipe = recipe_from(task, settings)
        validate_recipe(task, recipe)
        trial = directory / "trial"
        if trial.exists():
            trial.rename(directory / f"trial.interrupted-{int(time.time())}")
        results = train(task, recipe, prepared, trial, task.limits.per_trial_seconds)
        write_json(
            directory / "results.json",
            {"task": name, "settings_from": where, "found_score": found_score,
             "override": override, "settings": settings, **results},
        )
        score = results["score"]
        shown = "none" if score is None else f"{100 * score:.2f}"
        print(
            f"headroom {name} {label}: {shown} ({results['status']}, epochs "
            f"{results['epochs_completed']}, {results['gpu_seconds']:.0f} s; barebone best {100 * found_score:.2f})",
            flush=True,
        )


def _live(out: Path, queue: list[dict]) -> None:
    lines = [f"# Screening status ({now()})", "", "| Task | Seed | State | Start | Best so far by run |", "|---|---|---|---|---|"]
    for item in queue:
        status_path = out / "rollouts" / item["task"] / f"seed-{item['seed']}" / "barebone" / "status.json"
        start, curve = "", ""
        if status_path.exists():
            status = read_json(status_path)
            if status["starting_score"] is not None:
                start = f"{100 * status['starting_score']:.2f}"
            curve = " ".join(
                "-" if row["best_score_so_far"] is None else f"{100 * row['best_score_so_far']:.2f}"
                for row in status["runs"]
            )
        lines.append(f"| {item['task']} | {item['seed']} | {item['state']} | {start} | {curve} |")
    (out / "LIVE.md").write_text("\n".join(lines) + "\n")
    write_json(out / "queue.json", queue)


def _one_gpu(out: Path) -> None:
    """Training time is part of the protocol: one process, one visible GPU."""
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    if sys.platform != "linux" or len(env["hardware"]["cuda_devices"]) != 1:
        raise SystemExit("Run on the Linux GPU server with exactly one visible GPU.")
    record = out / "environment.json"
    if not record.exists():
        write_json(record, env)


def screen(data: Path, out: Path, env_file: Path, names: list[str], seeds: list[int]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    devices = env["hardware"]["cuda_devices"]
    if sys.platform != "linux" or len(devices) != 1:
        raise SystemExit("Run on the Linux GPU VM with exactly one visible GPU.")
    record = out / "environment.json"
    if not record.exists():
        write_json(record, env)
    llm = make_llm(out, env_file)
    write_json(out / "llm.json", llm.metadata())
    queue = [{"task": name, "seed": seed, "state": "waiting"} for seed in seeds for name in names]
    _live(out, queue)
    for item in queue:
        item["state"] = "running"
        _live(out, queue)
        started = time.monotonic()
        try:
            wait_for_data(data, item["task"])
            status = rollout(data, out, item["task"], item["seed"], llm)
            item["state"] = f"done ({status['stop_reason']})"
        except (InfrastructureFault, KeyboardInterrupt):
            item["state"] = "stopped: machine fault"
            _live(out, queue)
            raise
        except Exception as error:  # noqa: BLE001 - one broken task must not stop the queue.
            from .llm import ProviderUnavailable, SpendLimit

            item["state"] = f"error: {type(error).__name__}"
            errors = out / "errors"
            errors.mkdir(exist_ok=True)
            (errors / f"{item['task']}-seed-{item['seed']}.txt").write_text(traceback.format_exc())
            if isinstance(error, (ProviderUnavailable, SpendLimit)):
                _live(out, queue)
                raise
        item["minutes"] = round((time.monotonic() - started) / 60, 1)
        _live(out, queue)
        print(json.dumps(item), flush=True)
    print("screen: queue finished", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["data", "start", "rollout", "screen", "report", "transfer", "noise", "headroom",
                 "study", "exam", "ablate", "figures"],
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--tasks")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--override", default="{}")
    parser.add_argument("--rollouts", type=int, default=3)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--arm", default="barebone")
    parser.add_argument("--playbook", type=Path)
    parser.add_argument("--drop")
    parser.add_argument("--only")
    parser.add_argument("--practice-seed", type=int)
    args = parser.parse_args(argv)
    data = args.data.resolve() if args.data else None
    out = args.out.resolve() if args.out else None
    if args.command == "data":
        prepare_data(data, _names(args.tasks))
    elif args.command == "start":
        results = starting_model(data, out, args.task)
        print(json.dumps({k: v for k, v in results.items() if k != "curve"}, indent=1))
    elif args.command == "rollout":
        status = rollout(data, out, args.task, args.seed, make_llm(out, args.env_file))
        print(json.dumps(status, indent=1))
    elif args.command == "screen":
        screen(data, out, args.env_file, _names(args.tasks), [int(s) for s in args.seeds.split(",")])
    elif args.command in ("study", "exam", "ablate"):
        from . import study as stages

        _one_gpu(out)
        llm = make_llm(out, args.env_file)
        write_json(out / "llm.json", llm.metadata())
        seeds = [int(s) for s in args.seeds.split(",")]
        if args.command == "study":
            stages.study(data, out, args.task, args.label, args.rollouts, args.runs or 3, llm,
                         args.practice_seed)
        elif args.command == "exam":
            playbook = stages.load_playbook(args.playbook, args.drop)
            stages.exam(data, out, args.task, args.arm, playbook, seeds, args.runs or 1, llm)
        else:
            stages.ablate(data, out, args.task, args.label, args.playbook, seeds,
                          args.runs or 1, llm, args.only.split(",") if args.only else None)
    elif args.command == "figures":
        from .figures import write_figures

        print(write_figures(out))
    elif args.command == "transfer":
        transfer(data, out, _names(args.tasks))
    elif args.command == "headroom":
        headroom(data, out, _names(args.tasks), args.label, json.loads(args.override))
    elif args.command == "noise":
        noise(
            data, out, _names(args.tasks), [int(s) for s in args.seeds.split(",")],
            args.label, json.loads(args.override),
        )
    else:
        from .report import write_contrast, write_report

        if args.label:
            print(write_contrast(out, _names(args.tasks), args.label))
        else:
            print(write_report(out))


if __name__ == "__main__":
    main()
