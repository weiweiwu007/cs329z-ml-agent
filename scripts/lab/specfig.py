"""specfig.py OUT.png : exam score after the study, by how specific the playbook wording is.

One panel per exam task. Three bars: the playbook written under the strict general wording
(code-v13, general=1), under the added "Be general" sentence with exact sizes still allowed
(code-v14, general=lite), and under the original wording (code-v12, recipes). Bar = mean over
studies of each study's mean over 3 repeats; dots = single studies. Dashed line = the barebone
agent (before the study), pooled over every study in the panel: the barebone agent has an empty
playbook and the proposer prompt is identical in the three code versions, so all barebone
exams are repeats of one configuration. Grey band = +-1 standard deviation of the per-study
barebone means. Y = exam accuracy of the first and only training run, percent.
Writes OUT.csv with every number.
"""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/local/weiwei/rsi"
NAMES = {"letter-e5": "Letter\n(MLP)", "chess-e5": "Chess\n(MLP)", "cifar100-e5": "CIFAR-100\n(CNN)",
         "qnli-lora-75s": "QNLI\n(Transformer, LoRA)", "sst2-lora-75s": "SST-2\n(Transformer, LoRA)"}
LEVELS = [
    ("General\nrules", "#a9c1d9", ["r11-mgena:mlp", "r11-mgenb:mlp", "r11-mgenc:mlp", "r11-cgena:cnn", "r11-cgenb:cnn",
                                   "r11-cgenc:cnn", "r11-lgena:lora", "r11-lgenb:lora", "r11-lgenc:lora"]),
    ("Rules\nwith sizes", "#6a93bd", ["r12-mlita:mlp", "r12-mlitb:mlp", "r12-mlitc:mlp", "r12-clita:cnn", "r12-clitb:cnn",
                                      "r12-clitc:cnn", "r12-llita:lora", "r12-llitb:lora", "r12-llitc:lora"]),
    ("Recipes", "#2f5d8a", ["r10-mexpa:mlp", "r10-mexpb:mlp", "r7-mexpa:mlp", "r7-mexpb:mlp", "r7-mexpc:mlp",
                            "r10-cexp:cnn", "r10-cexpc:cnn", "r8-cexp:cnn", "r10-lexpb:lora", "r10-lexpc:lora", "r8-lexp:lora"]),
]


def scores(path):
    out = []
    for log in sorted(glob.glob(f"{path}/seed-*/log.jsonl")):
        for line in open(log):
            r = json.loads(line)["results"]["score"]
            if r is not None:
                out.append(100 * r)
    return out


m = lambda v: sum(v) / len(v)
sd = lambda v: (sum((x - m(v)) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5


def main():
    out = sys.argv[1]
    data = {}  # task -> level index -> list of (folder, before, after)
    for i, (_, _, specs) in enumerate(LEVELS):
        for spec in specs:
            folder, label = spec.split(":")
            for path in sorted(glob.glob(f"{R}/study-20261205-{folder}/exam/*")):
                task = path.split("/")[-1]
                arm = f"{label}-after-24" if os.path.isdir(f"{path}/{label}-after-24") else label
                b, a = scores(f"{path}/barebone"), scores(f"{path}/{arm}")
                if task in NAMES and len(b) == 3 and len(a) == 3:
                    data.setdefault(task, {}).setdefault(i, []).append((folder, b, a))
    tasks = [t for t in NAMES if t in data]
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.5 * len(tasks), 3.7), squeeze=False)
    rows = ["task,wording,study,before_mean,after_mean,before_repeats,after_repeats"]
    for ax, task in zip(axes[0], tasks):
        befores = [m(s[1]) for lv in data[task].values() for s in lv]
        pb, ps = m(befores), sd(befores)
        vals = list(befores)
        for i, (name, color, _) in enumerate(LEVELS):
            st = data[task].get(i, [])
            if not st:
                continue
            h = m([m(s[2]) for s in st])
            ax.bar([i], [h], color=color, width=0.66, zorder=2)
            ax.scatter([i] * len(st), [m(s[2]) for s in st], s=22, zorder=3, facecolors="white", edgecolors="black", linewidths=0.9)
            top = max([h] + [m(x[2]) for x in st])
            ax.annotate(f"{h - pb:+.1f}", (i, top), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, zorder=4)
            vals += [m(s[2]) for s in st]
            for folder, b, a in st:
                rows.append(f"{task},{name.replace(chr(10), ' ')},{folder},{m(b):.2f},{m(a):.2f},{' '.join(f'{v:.2f}' for v in b)},{' '.join(f'{v:.2f}' for v in a)}")
            rows.append(f"{task},{name.replace(chr(10), ' ')},MEAN n={len(st)},{m([m(s[1]) for s in st]):.2f},{h:.2f},,")
        rows.append(f"{task},POOLED_BEFORE n={len(befores)} sd={ps:.2f},,{pb:.2f},,,")
        ax.axhspan(pb - ps, pb + ps, color="#d9d9d9", zorder=1, alpha=0.7, linewidth=0)
        ax.axhline(pb, color="#555555", linestyle="--", linewidth=1.1, zorder=3)
        lo = 5 * int((min(vals) - 3) // 5)
        ax.set_ylim(lo, max(vals) + 0.16 * (max(vals) - lo))
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks(range(3)); ax.set_xticklabels([l[0] for l in LEVELS], fontsize=8)
        ax.set_title(NAMES[task], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Exam accuracy after the study (%)")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color="#555555", linestyle="--", linewidth=1.1)], ["Before the study (barebone agent)"], loc="upper right", fontsize=8, frameon=False)
    fig.supxlabel("Wording the agent used for its playbook  (less specific  ->  more specific)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200)
    open(out.replace(".png", ".csv"), "w").write("\n".join(rows) + "\n")
    print("\n".join(rows)); print("wrote", out)


main()
