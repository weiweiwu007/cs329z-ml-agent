"""sum3.py FOLDER : every arm of one study folder, one line each (mean and repeats)."""
import json, glob, os, sys
out = f"/local/weiwei/rsi/study-20261205-{sys.argv[1]}"
for task in sorted(os.listdir(f"{out}/exam")):
    for arm in sorted(os.listdir(f"{out}/exam/{task}")):
        sc = []
        for log in sorted(glob.glob(f"{out}/exam/{task}/{arm}/seed-*/log.jsonl")):
            for line in open(log):
                r = json.loads(line)["results"]["score"]
                if r is not None: sc.append(100 * r)
        if sc: print(f"{task:16s} {arm:16s} {sum(sc)/len(sc):6.2f} | " + " ".join(f"{s:.2f}" for s in sc))
