"""cutscan.py : exam runs in the studies of 2026-12-06 that were cut by the time limit or ran slowly."""
import json, glob, collections
R = "/local/weiwei/rsi"
rows = []
for p in sorted(glob.glob(f"{R}/study-20261205-r10-[cml]exp[d-k]/exam/*/*/seed-*/log.jsonl") + glob.glob(f"{R}/study-20261205-catchup/exam/*/*/seed-*/log.jsonl")):
    f = p.split("/")
    for line in open(p):
        e = json.loads(line); r = e["results"]
        rows.append((f[4][15:], f[6], f[7], f[8], e.get("run"), r.get("score"), r.get("seconds_per_epoch"), r.get("cut_by_time_limit"), r.get("epochs_completed"), json.dumps(e["settings"], sort_keys=True)))
# median seconds per epoch for identical settings on a task
med = collections.defaultdict(list)
for r in rows:
    if r[6]: med[(r[1], r[9])].append(r[6])
for r in rows:
    m = sorted(med[(r[1], r[9])])[0] if med[(r[1], r[9])] else None
    slow = r[6] and m and r[6] > 1.4 * m
    if r[7] or slow or r[5] is None:
        print(r[0], r[1], r[2], r[3], "run", r[4], "score", r[5], "s/epoch", r[6], "fastest-same-settings", m, "cut", r[7], "epochs", r[8])
