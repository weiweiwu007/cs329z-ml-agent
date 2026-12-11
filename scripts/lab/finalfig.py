"""finalfig.py OUT.png FOLDER:LABEL:FINALK[:d] ... : exam score before and after the study.

One panel per exam task, two bars: before the study (barebone agent) and after the study (the
same agent with the playbook it wrote in 24 practice rollouts). Y = exam accuracy of the first
and only training run, in percent. Bar = mean over studies of each study's mean over 3 repeats;
filled dots = single studies; crosses = studies marked ":d" (disturbed by a shared GPU),
which are not part of the bar. The arm after 24 rollouts is LABEL when FINALK is 24, otherwise
LABEL-after-24. Writes OUT.csv with every number.
"""
import glob, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/local/weiwei/rsi"
GREY, BLUE = "#8c8c8c", "#2f5d8a"
NAMES = {"letter-e5": "Letter\n(MLP)", "chess-e5": "Chess\n(MLP)", "cifar100-e5": "CIFAR-100\n(CNN)",
         "qnli-lora-75s": "QNLI\n(Transformer, LoRA)", "sst2-lora-75s": "SST-2\n(Transformer, LoRA)"}


def scores(path):
    out = []
    for log in sorted(glob.glob(f"{path}/seed-*/log.jsonl")):
        for line in open(log):
            r = json.loads(line)["results"]["score"]
            if r is not None:
                out.append(100 * r)
    return out


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    data = {}  # task -> list of (folder, disturbed, before, after)
    for spec in specs:
        parts = spec.split(":"); folder, label, final = parts[:3]; dist = len(parts) > 3
        arm = label if final == "24" else f"{label}-after-24"
        for path in sorted(glob.glob(f"{R}/study-20261205-{folder}/exam/*")):
            task = path.split("/")[-1]
            b, a = scores(f"{path}/barebone"), scores(f"{path}/{arm}")
            if task in NAMES and b and a:
                data.setdefault(task, []).append((folder, dist, b, a))
    tasks = [t for t in NAMES if t in data]
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.3 * len(tasks), 3.5), squeeze=False)
    rows = ["task,study,disturbed,before_mean,after_mean,before_repeats,after_repeats"]
    m = lambda v: sum(v) / len(v)
    for ax, task in zip(axes[0], tasks):
        clean = [s for s in data[task] if not s[1]]
        hb, ha = m([m(s[2]) for s in clean]), m([m(s[3]) for s in clean])
        ax.bar([0, 1], [hb, ha], color=[GREY, BLUE], width=0.62, zorder=2)
        for folder, dist, b, a in data[task]:
            for x, v in ((0, m(b)), (1, m(a))):
                ax.scatter([x], [v], s=26 if dist else 22, zorder=3, marker="x" if dist else "o", color="black" if dist else None, facecolors=None if dist else "white", edgecolors=None if dist else "black", linewidths=0.9)
            rows.append(f"{task},{folder},{int(dist)},{m(b):.2f},{m(a):.2f},{' '.join(f'{v:.2f}' for v in b)},{' '.join(f'{v:.2f}' for v in a)}")
        rows.append(f"{task},MEAN_OF_CLEAN_STUDIES,0,{hb:.2f},{ha:.2f},,")
        vals = [m(s[2]) for s in data[task]] + [m(s[3]) for s in data[task]]
        lo = 5 * int((min(vals) - 4) // 5)
        ax.set_ylim(lo, max(vals) + 0.12 * (max(vals) - lo))
        for x, v in ((0, hb), (1, ha)):
            ax.text(x, lo + 0.03 * (max(vals) - lo), f"{v:.1f}", ha="center", va="bottom", color="white", fontsize=9, zorder=4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Before\nthe study", "After\nthe study"], fontsize=8)
        ax.set_title(NAMES[task], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Exam accuracy, first training run (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    open(out.replace(".png", ".csv"), "w").write("\n".join(rows) + "\n")
    print("\n".join(rows)); print("wrote", out)


main()
