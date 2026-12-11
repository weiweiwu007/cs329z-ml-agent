"""ablfig.py OUT.png FOLDER:LABEL:TASK ... : exam score with a playbook that holds a single bullet.

One panel per FOLDER:LABEL:TASK. Bars from left: before the study (barebone agent), after the
study (full playbook, arm LABEL), then a playbook holding only bullet b1, b2, ... Y = exam accuracy
of the first and only training run, in percent, mean of 3 repeats; dots = repeats. Writes OUT.csv.
"""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/local/weiwei/rsi"
GREY, BLUE, LIGHT = "#8c8c8c", "#2f5d8a", "#9db7d1"
NAMES = {"letter-e5": "Letter (MLP)", "chess-e5": "Chess (MLP)", "cifar100-e5": "CIFAR-100 (CNN)",
         "qnli-lora-75s": "QNLI (Transformer, LoRA)", "sst2-lora-75s": "SST-2 (Transformer, LoRA)"}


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
    widths = []
    panels = []
    for spec in specs:
        folder, label, task = spec.split(":")
        exam = f"{R}/study-20261205-{folder}/exam/{task}"
        ids = sorted((a.split("-only-b")[1] for a in os.listdir(exam) if a.startswith(f"{label}-only-b")), key=int)
        bars = [("Before", GREY, scores(f"{exam}/barebone")), ("After", BLUE, scores(f"{exam}/{label}"))]
        bars += [(f"b{i}", LIGHT, scores(f"{exam}/{label}-only-b{i}")) for i in ids]
        panels.append((folder, task, bars)); widths.append(len(bars))
    fig, axes = plt.subplots(1, len(panels), figsize=(0.42 * sum(widths) + 1.1 * len(panels), 3.4), squeeze=False,
                             gridspec_kw={"width_ratios": widths})
    rows = ["study,task,arm,mean,repeats"]
    for ax, (folder, task, bars) in zip(axes[0], panels):
        means = [sum(s) / len(s) for _, _, s in bars]
        ax.bar(range(len(bars)), means, color=[c for _, c, _ in bars], width=0.7, zorder=2)
        allv = [v for _, _, s in bars for v in s]
        for x, (name, _, s) in enumerate(bars):
            ax.scatter([x] * len(s), s, s=9, color="black", zorder=3)
            rows.append(f"{folder},{task},{name},{sum(s) / len(s):.2f},{' '.join(f'{v:.2f}' for v in s)}")
        lo = 5 * int((min(allv) - 3) // 5)
        ax.set_ylim(lo, max(allv) + 0.08 * (max(allv) - lo))
        ax.axhline(means[1], color=BLUE, lw=0.8, ls="--", zorder=1)
        ax.set_xticks(range(len(bars))); ax.set_xticklabels([n for n, _, _ in bars], fontsize=7, rotation=0)
        ax.set_title(NAMES[task], fontsize=9)
        ax.set_xlabel("Playbook with a single bullet", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Exam accuracy, first training run (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    open(out.replace(".png", ".csv"), "w").write("\n".join(rows) + "\n")
    print("wrote", out)


main()
