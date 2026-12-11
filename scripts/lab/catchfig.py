"""catchfig.py OUT.png : how many training runs with feedback the barebone agent needs.

One panel per exam task. X = number of training runs the barebone agent has used in one exam
rollout with analyzer feedback (arm barebone-3runs, study-20261205-catchup). Y = best exam
accuracy so far, percent: thin grey lines = the 3 repeats, thick grey line = their mean.
Blue line = the playbook agent's first and only run, mean over all clean recipe studies
(code-v12, 24 practice rollouts); dotted blue = the best single study. A run without a score
(failed or cut before the first epoch) leaves the best-so-far unchanged.
Writes OUT.csv.
"""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/local/weiwei/rsi"
NAMES = {"letter-e5": "Letter\n(MLP)", "chess-e5": "Chess\n(MLP)", "cifar100-e5": "CIFAR-100\n(CNN)",
         "qnli-lora-75s": "QNLI\n(Transformer, LoRA)", "sst2-lora-75s": "SST-2\n(Transformer, LoRA)"}
SKIP = {"r10-lexp", "r10-cexpb", "r10-cexpd", "r10-cexpe", "r10-lexpd", "r10-lexpe"}  # disturbed or stopped
GREY, BLUE = "#8c8c8c", "#2f5d8a"
m = lambda v: sum(v) / len(v)


def scores(path):
    out = []
    for log in sorted(glob.glob(f"{path}/seed-*/log.jsonl")):
        for line in open(log):
            r = json.loads(line)["results"]["score"]
            if r is not None:
                out.append(100 * r)
    return out


def main():
    out = sys.argv[1]
    rows = ["task,series,study_or_repeat,after_run_1,after_run_2,after_run_3"]
    tasks = list(NAMES)
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.5 * len(tasks), 3.6), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        curves = []
        for log in sorted(glob.glob(f"{R}/study-20261205-catchup/exam/{task}/barebone-3runs/seed-*/log.jsonl")):
            best, cur = [], None
            for line in open(log):
                s = json.loads(line)["results"]["score"]
                if s is not None:
                    cur = 100 * s if cur is None else max(cur, 100 * s)
                best.append(cur)
            if len(best) == 3 and best[0] is not None:
                curves.append(best)
                rows.append(f"{task},barebone with feedback,{log.split('/')[-2]}," + ",".join(f"{v:.2f}" for v in best))
        studies = []
        for folder in sorted(glob.glob(f"{R}/study-20261205-r10-?exp*") + glob.glob(f"{R}/study-20261205-r7-mexp[abc]") + glob.glob(f"{R}/study-20261205-r8-?exp")):
            name = folder.split("study-20261205-")[1]
            if name in SKIP:
                continue
            label = {"m": "mlp", "c": "cnn", "l": "lora"}[name.split("-")[1][0]]
            path = f"{folder}/exam/{task}"
            arm = f"{label}-after-24" if os.path.isdir(f"{path}/{label}-after-24") else label
            a = scores(f"{path}/{arm}")
            if len(a) == 3:
                studies.append((name, m(a)))
        for c in curves:
            ax.plot([1, 2, 3], c, color=GREY, linewidth=0.8, alpha=0.6, zorder=2)
        mean = [m([c[i] for c in curves]) for i in range(3)]
        ax.plot([1, 2, 3], mean, color="#4d4d4d", linewidth=2.2, marker="o", markersize=5, zorder=3, label="Barebone agent,\nbest so far with feedback")
        pm, pbest = m([s[1] for s in studies]), max(studies, key=lambda s: s[1])
        ax.axhline(pm, color=BLUE, linewidth=2, zorder=2, label=f"Playbook agent, first run\n(mean of studies)")
        ax.axhline(pbest[1], color=BLUE, linewidth=1.3, linestyle=":", zorder=2, label="Playbook agent, first run\n(best study)")
        rows.append(f"{task},barebone with feedback,MEAN n={len(curves)}," + ",".join(f"{v:.2f}" for v in mean))
        rows.append(f"{task},playbook first run,MEAN n={len(studies)},{pm:.2f},,")
        rows.append(f"{task},playbook first run,BEST {pbest[0]},{pbest[1]:.2f},,")
        ax.set_xticks([1, 2, 3]); ax.set_xlim(0.8, 3.2)
        ax.set_title(NAMES[task], fontsize=9)
        ax.set_xlabel("Training runs used", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Exam accuracy (%)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out, dpi=200)
    open(out.replace(".png", ".csv"), "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


main()
