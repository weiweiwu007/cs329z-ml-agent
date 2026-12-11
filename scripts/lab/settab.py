"""settab.py OUT.csv : what the agent chose in the exam, per exam task and playbook wording.

For the barebone agent (all studies pooled) and for each wording (see specfig.py), over all
exam runs (studies x 3 repeats): median trainable parameter count, median training seconds, and
the most common value of the main settings with how many runs chose it.
"""
import collections, glob, json, os, sys
out = sys.argv[1]; sys.argv = [sys.argv[0], "/dev/null"]
exec(open("/local/weiwei/rsi/specfig.py").read().replace("\nmain()\n", "\n"))
KEYS = {"mlp": ["hidden_sizes", "activation", "optimizer", "learning_rate", "schedule", "batch_size"],
        "cnn": ["cnn_channels", "cnn_blocks", "optimizer", "learning_rate", "schedule", "batch_size", "augmentation"],
        "lora": ["lora_rank", "lora_alpha", "lora_layers", "lora_targets", "learning_rate", "batch_size", "max_length"]}
med = lambda v: sorted(v)[len(v) // 2]
runs = {}  # (task, level name) -> list of (settings, results)
kind = {}
for i, (name, _, specs) in enumerate(LEVELS):
    for spec in specs:
        folder, label = spec.split(":")
        for path in sorted(glob.glob(f"{R}/study-20261205-{folder}/exam/*")):
            task = path.split("/")[-1]
            if task not in NAMES: continue
            kind[task] = label
            arm = f"{label}-after-24" if os.path.isdir(f"{path}/{label}-after-24") else label
            for a, key in (("barebone", "Barebone"), (arm, name.replace("\n", " "))):
                for log in sorted(glob.glob(f"{path}/{a}/seed-*/log.jsonl")):
                    e = json.loads(open(log).readline())
                    if e["results"]["score"] is not None:
                        runs.setdefault((task, key), []).append((e["settings"], e["results"]))
rows = ["task,arm,runs,mean_score,median_parameters,median_training_seconds,cut_by_time_limit,most_common_settings"]
for task in NAMES:
    for key in ["Barebone"] + [l[0].replace("\n", " ") for l in LEVELS]:
        rs = runs.get((task, key))
        if not rs: continue
        common = []
        for k in KEYS[kind[task]]:
            c = collections.Counter(json.dumps(s.get(k)) for s, _ in rs).most_common(1)[0]
            common.append(f"{k}={c[0]} ({c[1]}/{len(rs)})")
        rows.append(f"{task},{key},{len(rs)},{100 * m([r['score'] for _, r in rs]):.1f},{med([r['parameter_count'] for _, r in rs])},"
                    f"{med([r['training_seconds'] for _, r in rs]):.0f},{sum(bool(r.get('cut_by_time_limit')) for _, r in rs)},\"{'; '.join(common)}\"")
open(out, "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
