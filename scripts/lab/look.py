import json, sys, glob, os
import os; out = os.environ.get("LOOK_OUT", "/local/weiwei/rsi/study-20261205")
def row(e):
    s, r = e["settings"], e["results"]
    sc = "none" if r["score"] is None else f"{100*r['score']:.2f}"
    arch = s.get("hidden_sizes") if "cnn_channels" not in s else f"ch{s['cnn_channels']} bl{s['cnn_blocks']} aug={s.get('augmentation')}"
    lora = f" r{s['lora_rank']} a{s['lora_alpha']} {s['lora_targets']} L{s['lora_layers']} len{s.get('max_length')}" if s.get("lora_rank") else ""
    return (f"{e['run']:>4} {sc:>6} ep{r['epochs_completed']:>2}/{s['epochs']:<2} {r['gpu_seconds']:>5.0f}s {arch}{lora} {s.get('optimizer')} lr{s['learning_rate']} wd{s['weight_decay']} "
            f"bs{s['batch_size']} {s.get('schedule')} do{s.get('dropout')} {r['status'] if r['status']!='completed' else ''}")
for what in sys.argv[1:]:
    kind, name = what.split(":")
    if kind == "study":
        print(f"===== study {name}")
        print(open(f"{out}/study/{name}/playbook.md").read()[:6000])
        for log in sorted(glob.glob(f"{out}/study/{name}/rollout-*/log.jsonl")):
            for line in open(log): print(row(json.loads(line)))
    else:
        for arm in sorted(os.listdir(f"{out}/exam/{name}")):
            if "minus" in arm and "-v" not in sys.argv[0]:
                scores = []
                for log in sorted(glob.glob(f"{out}/exam/{name}/{arm}/seed-*/log.jsonl")):
                    for line in open(log):
                        r = json.loads(line)["results"]["score"]; scores.append("none" if r is None else f"{100*r:.2f}")
                print(f"== exam {name} {arm}: {' '.join(scores)}")
                continue
            print(f"== exam {name} {arm}")
            for log in sorted(glob.glob(f"{out}/exam/{name}/{arm}/seed-*/log.jsonl")):
                for line in open(log): print(row(json.loads(line)))
