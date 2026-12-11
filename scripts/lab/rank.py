"""rank.py [OUT.csv] : every clean recipe study (code-v12, explore=1, 24 practice rollouts), ranked
per exam task by the exam accuracy after the study (mean of 3 repeats). Disturbed and stopped
studies are left out (r10-lexp, r10-cexpb, r10-cexpd/e, r10-lexpd/e)."""
import glob, json, os, sys
R = "/local/weiwei/rsi"
TASKS = ["letter-e5", "chess-e5", "cifar100-e5", "qnli-lora-75s", "sst2-lora-75s"]
SKIP = {"r10-lexp", "r10-cexpb", "r10-cexpd", "r10-cexpe", "r10-lexpd", "r10-lexpe"}
m = lambda v: sum(v) / len(v)
def scores(path):
    out = []
    for log in sorted(glob.glob(f"{path}/seed-*/log.jsonl")):
        for line in open(log):
            r = json.loads(line)["results"]["score"]
            if r is not None: out.append(100 * r)
    return out
rows = ["task,rank,study,before,after,gain,after_repeats,bullets,has_ablation,has_curve"]
for task in TASKS:
    st = []
    for folder in sorted(glob.glob(f"{R}/study-20261205-r10-?exp*") + glob.glob(f"{R}/study-20261205-r7-mexp[abc]") + glob.glob(f"{R}/study-20261205-r8-?exp")):
        name = folder.split("study-20261205-")[1]
        if name in SKIP: continue
        label = {"m": "mlp", "c": "cnn", "l": "lora"}[name.split("-")[1][0]]
        path = f"{folder}/exam/{task}"
        arm = f"{label}-after-24" if os.path.isdir(f"{path}/{label}-after-24") else label
        b, a = scores(f"{path}/barebone"), scores(f"{path}/{arm}")
        if len(b) >= 2 and len(a) == 3:  # a barebone repeat without a score (no epoch finished in the time limit) is left out of "before"
            nb = len(json.load(open(f"{folder}/study/{label}/playbook.json"))["bullets"])
            st.append((m(a), name, m(b), a, nb, bool(glob.glob(f"{path}/{label}-minus-*")), bool(glob.glob(f"{path}/{label}-after-0*"))))
    st.sort(reverse=True)
    print(f"\n{task}: {len(st)} studies, mean before {m([s[2] for s in st]):.1f}, mean after {m([s[0] for s in st]):.1f}")
    for i, (a, name, b, reps, nb, ab, cu) in enumerate(st, 1):
        print(f"  {i:2d} {name:10s} {b:5.1f} -> {a:5.1f} ({a - b:+5.1f}) | {' '.join(f'{v:.1f}' for v in reps)} | bullets {nb}{' | ablation' if ab else ''}{' | curve' if cu else ''}")
        rows.append(f"{task},{i},{name},{b:.2f},{a:.2f},{a - b:+.2f},{' '.join(f'{v:.2f}' for v in reps)},{nb},{int(ab)},{int(cu)}")
if len(sys.argv) > 1: open(sys.argv[1], "w").write("\n".join(rows) + "\n")
