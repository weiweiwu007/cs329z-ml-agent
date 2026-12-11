import json, glob, os, sys
R = "/local/weiwei/rsi"
for d in sys.argv[1:]:
    out = f"{R}/{d}"
    print("####", d)
    for task in sorted(os.listdir(f"{out}/exam")) if os.path.isdir(f"{out}/exam") else []:
        for arm in sorted(os.listdir(f"{out}/exam/{task}")):
            sc = []
            for log in sorted(glob.glob(f"{out}/exam/{task}/{arm}/seed-*/log.jsonl")):
                for line in open(log):
                    r = json.loads(line)["results"]["score"]
                    sc.append(None if r is None else 100 * r)
            ok = [s for s in sc if s is not None]
            mean = sum(ok) / len(ok) if ok else float("nan")
            print(f"  {task:18s} {arm:16s} mean {mean:6.2f} | " + " ".join("none" if s is None else f"{s:.2f}" for s in sc))
