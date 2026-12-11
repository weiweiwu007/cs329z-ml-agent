"""ablcheck.py FOLDER TASK LABEL : for each exam arm, the settings proposed (seed 1), whether they equal
the full-playbook arm's, and how many playbook bullets the proposer saw."""
import json, glob, sys, os
f, task, lab = sys.argv[1:4]
E = f"/local/weiwei/rsi/study-20261205-{f}/exam/{task}"
def prop(arm, seed=1):
    p = f"{E}/{arm}/seed-{seed}/run-1/proposal.json"
    if not os.path.exists(p): return None
    d = json.load(open(p)); return d.get("settings", d)
def nb(arm, seed=1):
    m = f"{E}/{arm}/seed-{seed}/manifest.json"
    try:
        d = json.load(open(m)); pb = d.get("playbook") or d.get("playbook_bullets") or []
        return len(pb) if isinstance(pb, list) else str(pb)[:40]
    except Exception as e: return "?"
full = prop(lab)
for arm in sorted(os.listdir(E)):
    if "after" in arm: continue
    s = prop(arm)
    if s is None: print(arm, "no proposal"); continue
    diff = {k: (full.get(k), v) for k, v in s.items() if full.get(k) != v} if arm != lab else {}
    print(f"{arm:16s} bullets seen {nb(arm)} | same as full: {not diff and arm != 'barebone'} | diff {json.dumps(diff)[:230]}")
print("full:", json.dumps(full)[:600])
