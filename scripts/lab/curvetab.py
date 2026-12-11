"""curvetab.py FOLDER LABEL : exam mean per number of practice rollouts (arms LABEL-after-KK; LABEL itself is the 12-rollout playbook unless FINAL is given)."""
import json, glob, os, sys
folder, label = sys.argv[1], sys.argv[2]
final = int(sys.argv[3]) if len(sys.argv) > 3 else 12
out = f"/local/weiwei/rsi/study-20261205-{folder}"
for task in sorted(os.listdir(f"{out}/exam")):
    pts = {}
    for arm in os.listdir(f"{out}/exam/{task}"):
        if arm == "barebone": k = 0
        elif arm == label: k = final
        elif arm.startswith(f"{label}-after-"): k = int(arm.split("-after-")[1])
        else: continue
        sc = []
        for log in glob.glob(f"{out}/exam/{task}/{arm}/seed-*/log.jsonl"):
            for line in open(log):
                r = json.loads(line)["results"]["score"]
                if r is not None: sc.append(100 * r)
        if sc: pts[k] = sum(sc) / len(sc)
    print(f"{folder:10s} {task:16s} " + "  ".join(f"{k}:{v:.1f}" for k, v in sorted(pts.items())))
