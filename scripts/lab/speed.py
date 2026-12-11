"""speed.py FOLDER LABEL : seconds per epoch of every practice run, to spot runs slowed by a busy GPU."""
import json, glob, sys
out = f"/local/weiwei/rsi/study-20261205-{sys.argv[1]}/study/{sys.argv[2]}"
for log in sorted(glob.glob(f"{out}/rollout-*/log.jsonl"), key=lambda p: int(p.split("rollout-")[1].split("/")[0])):
    row = []
    for line in open(log):
        e = json.loads(line); r = e["results"]; s = e["settings"]
        size = s.get("cnn_channels") or s.get("lora_rank")
        row.append(f"{e['run']}:{r['seconds_per_epoch'] or 0:.1f}s/ep bs{s['batch_size']} {size} {r['epochs_completed']}ep{'*' if r.get('cut_by_time_limit') else ''} {e['time'][11:16] if isinstance(e.get('time'), str) else ''}")
    print(" | ".join(row))
