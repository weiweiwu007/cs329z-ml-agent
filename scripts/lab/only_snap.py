"""only_snap.py OUT LABEL : for each bullet of the final playbook, write a playbook that holds only
that bullet (OUT/study/LABEL/snapshots/only-bN.json) and print the bullet ids."""
import json, sys
from pathlib import Path
study = Path(sys.argv[1]) / "study" / sys.argv[2]
pb = json.loads((study / "playbook.json").read_text())
(study / "snapshots").mkdir(exist_ok=True)
for b in pb["bullets"]:
    snap = {"bullets": [b], "next_id": pb.get("next_id", len(pb["bullets"]) + 1), "version": pb.get("version"),
            "finished": True, "only_bullet": b["id"], "source": "playbook.json"}
    (study / "snapshots" / f"only-{b['id']}.json").write_text(json.dumps(snap, indent=2))
    print(b["id"])
