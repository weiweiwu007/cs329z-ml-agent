"""curvefig.py OUT.png FOLDER:LABEL:FINALK ... : exam score against the number of practice rollouts.

One panel per exam task. X = practice rollouts in the study (0 = barebone agent, before the
study). Y = exam accuracy of the first and only training run, in percent. One thin line per
study (mean of its repeats, dots = repeats); the thick line is the mean over studies.
The arm LABEL holds the playbook after FINALK rollouts; arms LABEL-after-KK hold the others.
"""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/local/weiwei/rsi"
GREY, BLUE, LIGHT = "#8c8c8c", "#2f5d8a", "#9db7d1"
NAMES = {"letter-e5": "Letter (MLP)", "chess-e5": "Chess (MLP)", "cifar100-e5": "CIFAR-100 (CNN)",
         "qnli-lora-75s": "QNLI (Transformer, LoRA)", "sst2-lora-75s": "SST-2 (Transformer, LoRA)",
         "covertype15k-e5": "Covertype 15k (MLP)", "covertype-e5": "Covertype (MLP)"}


def scores(path):
    out = []
    for log in sorted(glob.glob(f"{path}/seed-*/log.jsonl")):
        for line in open(log):
            r = json.loads(line)["results"]["score"]
            if r is not None:
                out.append(100 * r)
    return out


def collect(specs):
    data = {}  # task -> study -> k -> [scores]
    for spec in specs:
        folder, label, final = spec.split(":")
        exam = f"{R}/study-20261205-{folder}/exam"
        for task in sorted(os.listdir(exam)):
            for arm in os.listdir(f"{exam}/{task}"):
                if arm == "barebone": k = 0
                elif arm == label: k = int(final)
                elif arm.startswith(f"{label}-after-"): k = int(arm.split("-after-")[1])
                else: continue
                s = scores(f"{exam}/{task}/{arm}")
                if s:
                    data.setdefault(task, {}).setdefault(folder, {})[k] = s
    return data


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    data = collect(specs)
    tasks = [t for t in NAMES if t in data]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 3.4), squeeze=False)
    rows = ["task,study,practice_rollouts,mean,repeats"]
    for ax, task in zip(axes[0], tasks):
        allk = sorted({k for study in data[task].values() for k in study})
        for folder, study in sorted(data[task].items()):
            ks = sorted(study)
            means = [sum(study[k]) / len(study[k]) for k in ks]
            ax.plot(ks, means, color=LIGHT, lw=1.2, zorder=2)
            for k in ks:
                ax.scatter([k] * len(study[k]), study[k], s=7, color=LIGHT, zorder=2)
                rows.append(f"{task},{folder},{k},{sum(study[k]) / len(study[k]):.2f},{' '.join(f'{v:.2f}' for v in study[k])}")
        common = [k for k in allk if all(k in study for study in data[task].values())]
        mean = [sum(sum(s[k]) / len(s[k]) for s in data[task].values()) / len(data[task]) for k in common]
        ax.plot(common, mean, color=BLUE, lw=2.4, marker="o", ms=4, zorder=3,
                label="Mean over studies" if len(data[task]) > 1 else "Mean of 3 repeats")
        ax.axhline(mean[0], color=GREY, lw=1, ls="--", zorder=1)
        ax.text(common[-1], mean[0], " before the study", color=GREY, fontsize=7, va="bottom", ha="right")
        ax.set_title(NAMES[task], fontsize=10)
        ax.set_xlabel("Practice rollouts in the study")
        ax.set_xticks([k for k in allk if k not in (1, 2)] if len(allk) > 7 else allk)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    axes[0][0].set_ylabel("Exam accuracy, first training run (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    open(out.replace(".png", ".csv"), "w").write("\n".join(rows) + "\n")
    print("wrote", out)


main()
