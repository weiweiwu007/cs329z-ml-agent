"""setcmp.py TASK FOLDER:ARM ... : key settings proposed in the exam (all repeats) and the score."""
import json, glob, sys
task = sys.argv[1]
keys = ["hidden_sizes", "learning_rate", "schedule", "optimizer", "batch_size", "epochs", "dropout", "activation", "normalization", "weight_decay"]
for spec in sys.argv[2:]:
    f, arm = spec.split(":")
    for p in sorted(glob.glob(f"/local/weiwei/rsi/study-20261205-{f}/exam/{task}/{arm}/seed-*/log.jsonl")):
        e = json.loads(open(p).readline()); s = e["settings"]; r = e["results"]
        print(f"{f:10s} {arm:9s} {100*r['score']:.1f} | " + " ".join(f"{k.split('_')[0][:5]}={s.get(k)}" for k in keys) + f" | params {r.get('parameter_count')}")
