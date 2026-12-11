"""curve_snap.py OUT LABEL K... : write the playbook as it stood after K practice rollouts.

The snapshot is rebuilt from the study log: playbook_after of the last training run of rollout K
(or of the latest earlier rollout that has runs). Output: OUT/study/LABEL/snapshots/after-KK.json.
"""
import json, sys
from pathlib import Path
out, label = Path(sys.argv[1]), sys.argv[2]
study = out / "study" / label
(study / "snapshots").mkdir(exist_ok=True)
for k in map(int, sys.argv[3:]):
    entry, source = None, None
    for r in range(k, 0, -1):
        log = study / f"rollout-{r}" / "log.jsonl"
        lines = [l for l in log.read_text().splitlines() if l] if log.exists() else []
        if lines:
            entry, source = json.loads(lines[-1]), f"rollout-{r}/log.jsonl run {json.loads(lines[-1])['run']}"
            break
    if entry is None:
        raise SystemExit(f"no runs up to rollout {k}")
    after = entry["playbook_after"]
    snap = {"bullets": after["bullets"], "next_id": after.get("next_id", len(after["bullets"]) + 1),
            "version": after.get("version", entry.get("playbook_version")), "finished": True,
            "after_rollouts": k, "source": source}
    path = study / "snapshots" / f"after-{k:02d}.json"
    path.write_text(json.dumps(snap, indent=2))
    print(path, "bullets", len(snap["bullets"]), "version", snap["version"])
