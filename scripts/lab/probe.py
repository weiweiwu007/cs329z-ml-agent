"""No-LLM probe: train one task once with given settings. For choosing limits only, never a result.

  python probe.py TASK LABEL BASE OVERRIDE_JSON   (BASE: 'start' or a log.jsonl whose first entry gives settings)
"""
import json, sys, time
from pathlib import Path

from rsi_ml.rsi.statement import recipe_from, settings_of
from rsi_ml.rsi.tasks import build_task
from rsi_ml.rsi.trainer import train
from rsi_ml.storage import write_json
from rsi_ml.tasks.registry import prepare_task, validate_recipe

R = Path("/local/weiwei/rsi")
name, label, base, override = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
task = build_task(R / "data", name, 1)
settings = settings_of(task, task.initial_recipe) if base == "start" else json.loads(Path(base).read_text().splitlines()[0])["settings"]
settings = {**settings, **override}
directory = R / "probes" / name / label
if (directory / "results.json").exists():
    sys.exit(0)
prepared = R / "probes" / "prepared" / name
if not (prepared / "manifest.json").exists():
    prepare_task(task, prepared)
recipe = recipe_from(task, settings)
validate_recipe(task, recipe)
results = train(task, recipe, prepared, directory / "trial", task.limits.per_trial_seconds)
write_json(directory / "results.json", {"task": name, "label": label, "settings": settings, **results})
score = "none" if results["score"] is None else f"{100 * results['score']:.2f}"
print(f"probe {name} {label}: {score} ep{results['epochs_completed']}/{settings['epochs']} {results['gpu_seconds']:.0f}s {results['status']} {json.dumps(override)}", flush=True)
