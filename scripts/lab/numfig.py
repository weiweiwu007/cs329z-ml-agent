"""numfig.py OUT.png : exam gain against how many numbers the playbook contains.

One dot per study. X = count of numbers written in the study's final playbook (regular
expression for digits over all bullet texts; "32x32" counts as two). Y = exam accuracy after
the study minus the barebone accuracy pooled over all studies of that task (see specfig.py),
in points. Colour = the wording the updater worked under. One panel per exam task.
Writes OUT.csv.
"""
import glob, json, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.argv, out = [sys.argv[0], "/dev/null"], sys.argv[1]
src = open("/local/weiwei/rsi/specfig.py").read().replace("\nmain()\n", "\n")
exec(src)

rows = ["task,wording,study,numbers_in_playbook,bullets,after_mean,pooled_before,gain"]
data = {}
for i, (name, color, specs) in enumerate(LEVELS):
    for spec in specs:
        folder, label = spec.split(":")
        try:
            pb = json.load(open(f"{R}/study-20261205-{folder}/study/{label}/playbook.json"))
        except Exception:
            continue
        text = " ".join(b["text"] for b in pb["bullets"])
        n = len(re.findall(r"\d+(?:\.\d+)?", text))
        for path in sorted(glob.glob(f"{R}/study-20261205-{folder}/exam/*")):
            task = path.split("/")[-1]
            arm = f"{label}-after-24" if os.path.isdir(f"{path}/{label}-after-24") else label
            b, a = scores(f"{path}/barebone"), scores(f"{path}/{arm}")
            if task in NAMES and len(b) == 3 and len(a) == 3:
                data.setdefault(task, []).append((i, folder, n, len(pb["bullets"]), m(b), m(a)))
tasks = [t for t in NAMES if t in data]
fig, axes = plt.subplots(1, len(tasks), figsize=(2.5 * len(tasks), 3.4), squeeze=False)
for ax, task in zip(axes[0], tasks):
    pbm = m([d[4] for d in data[task]])
    for i, (name, color, _) in enumerate(LEVELS):
        pts = [d for d in data[task] if d[0] == i]
        ax.scatter([d[2] for d in pts], [d[5] - pbm for d in pts], s=34, color=color, edgecolors="black", linewidths=0.7, zorder=3,
                   label=name.replace("\n", " "))
        for d in pts:
            rows.append(f"{task},{name.replace(chr(10), ' ')},{d[1]},{d[2]},{d[3]},{d[5]:.2f},{pbm:.2f},{d[5] - pbm:+.2f}")
    ax.axhline(0, color="#555555", linestyle="--", linewidth=1)
    ax.set_title(NAMES[task], fontsize=9)
    ax.set_xlabel("Numbers in the playbook", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
axes[0][0].set_ylabel("Exam gain over barebone (points)")
axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(out, dpi=200)
open(out.replace(".png", ".csv"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
