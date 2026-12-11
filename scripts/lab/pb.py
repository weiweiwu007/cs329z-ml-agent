"""pb.py FOLDER LABEL ... : print the current playbook of each study."""
import json, sys, glob
a = sys.argv[1:]
for f, l in zip(a[0::2], a[1::2]):
    base = f"/local/weiwei/rsi/study-20261205-{f}/study/{l}"
    n = len(glob.glob(base + "/rollout-*"))
    try: d = json.load(open(base + "/playbook.json"))
    except Exception as e: print(f"== {f}: no playbook yet"); continue
    print(f"== {f} (rollouts started {n}, version {d.get('version')})")
    for b in d["bullets"]: print("  ", b["id"], "|", b["text"])
