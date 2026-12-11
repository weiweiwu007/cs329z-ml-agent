"""dist.py FOLDER LABEL FIRST LAST : per practice run, seconds per epoch, epochs done, and score."""
import json, sys
f, lab, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for k in range(a, b + 1):
    row = []
    for line in open(f"/local/weiwei/rsi/study-20261205-{f}/study/{lab}/rollout-{k}/log.jsonl"):
        e = json.loads(line); r = e["results"]
        sc = next((r[x] for x in ("score", "final_score", "best_val_accuracy", "val_accuracy", "accuracy") if x in r and r[x] is not None), None)
        if sc is None: sc = [kk for kk in r.keys()]
        row.append(f"{r['seconds_per_epoch'] or 0:.0f}s/ep {r['epochs_completed']}ep{'*' if r.get('cut_by_time_limit') else ''} {sc if not isinstance(sc, float) else round(sc*100 if sc <= 1 else sc, 1)}")
    print(k, " | ".join(row))
