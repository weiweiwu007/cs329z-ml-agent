"""sum2.py [pattern] : compact table, one line per study folder: playbook-arm exam scores per task (no ablations)."""
import json, glob, os, sys
R = "/local/weiwei/rsi"
pat = sys.argv[1] if len(sys.argv) > 1 else "r*"
for out in sorted(glob.glob(f"{R}/study-20261205-{pat}")):
    name = os.path.basename(out).replace("study-20261205-", "")
    cells = []
    for task in sorted(os.listdir(f"{out}/exam")) if os.path.isdir(f"{out}/exam") else []:
        for arm in sorted(os.listdir(f"{out}/exam/{task}")):
            if "minus" in arm or "after" in arm: continue
            sc = []
            for log in sorted(glob.glob(f"{out}/exam/{task}/{arm}/seed-*/log.jsonl")):
                for line in open(log):
                    r = json.loads(line)["results"]["score"]
                    if r is not None: sc.append(100 * r)
            if arm == "barebone" or not sc: continue
            cells.append(f"{task.replace('-lora-75s','').replace('-e5','')} {sum(sc)/len(sc):.1f} ({' '.join(f'{s:.1f}' for s in sc)})")
    if cells: print(f"{name:14s} " + " | ".join(cells))
# pooled barebone
pool = {}
for log in glob.glob(f"{R}/study-20261205-r[1-9]*/exam/*/barebone/seed-*/log.jsonl"):
    task = log.split("/exam/")[1].split("/")[0]
    for line in open(log):
        r = json.loads(line)["results"]["score"]
        if r is not None: pool.setdefault(task, []).append(100 * r)
for task, sc in sorted(pool.items()):
    sc.sort(); print(f"barebone {task:18s} n={len(sc):2d} mean {sum(sc)/len(sc):.2f} min {sc[0]:.2f} max {sc[-1]:.2f}")
