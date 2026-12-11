"""striptab.py FOLDER:LABEL:FINALK ... : barebone, full playbook after 24 rollouts, and stripped playbook."""
import glob, json, sys
def sc(p):
    o = []
    for log in sorted(glob.glob(p + "/seed-*/log.jsonl")):
        for line in open(log):
            r = json.loads(line)["results"]["score"]
            if r is not None: o.append(100 * r)
    return o
m = lambda v: sum(v) / len(v) if v else float("nan")
agg = {}
for spec in sys.argv[1:]:
    f, l, k = spec.split(":")
    full = l if k == "24" else f"{l}-after-24"
    for path in sorted(glob.glob(f"/local/weiwei/rsi/study-20261205-{f}/exam/*")):
        t = path.split("/")[-1]
        b, a, s = sc(path + "/barebone"), sc(f"{path}/{full}"), sc(f"{path}/{l}-stripped")
        print(f"{t:14s} {f:10s} before {m(b):5.1f} | full {m(a):5.1f} | stripped {m(s):5.1f} ({' '.join(f'{v:.1f}' for v in s)})")
        if s: agg.setdefault(t, []).append((m(b), m(a), m(s)))
for t, v in agg.items():
    print(f"MEAN {t:14s} n={len(v)} before {m([x[0] for x in v]):.1f} | full {m([x[1] for x in v]):.1f} | stripped {m([x[2] for x in v]):.1f}")
