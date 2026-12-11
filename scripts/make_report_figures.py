"""Draw the figures of the final report from the saved result tables. No GPU, no LLM calls.

    python scripts/make_report_figures.py

Reads results/tables/*.csv and writes the four result figures (PNG and PDF) and stats.txt
(every number quoted in the report) to results/figures/.
Needs only matplotlib.
"""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results" / "tables"
OUT = HERE.parent / "results" / "figures"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    for suffix, extra in ((".pdf", {}), (".png", {"dpi": 200})):
        fig.savefig(OUT / (name + suffix), bbox_inches="tight", pad_inches=0.02, **extra)

BLUE, LIGHT, MID, GRAY, DARK = "#2563EB", "#BFDBFE", "#60A5FA", "#9CA3AF", "#1F2937"
TASKS = ["letter-e5", "chess-e5", "cifar100-e5", "qnli-lora-75s", "sst2-lora-75s"]
NAME = {"letter-e5": "Letter", "chess-e5": "Chess", "cifar100-e5": "CIFAR-100",
        "qnli-lora-75s": "QNLI", "sst2-lora-75s": "SST-2"}
KIND = {"letter-e5": "MLP", "chess-e5": "MLP", "cifar100-e5": "CNN",
        "qnli-lora-75s": "Transformer", "sst2-lora-75s": "Transformer"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42})


def rows(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def sem(v):
    return st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0.0


lines = []

# ---- Every recipe study: exam before and after ---------------------------------------------
studies = defaultdict(list)
for r in rows("all-recipe-studies-ranked.csv"):
    studies[r["task"]].append((r["study"], float(r["before"]), float(r["after"])))

lines.append("MAIN RESULT (all studies): task, n, before mean, after mean +- sem, mean gain +- sem, "
             "studies improved, best after, worst after")
main = {}
for t in TASKS:
    b = [x[1] for x in studies[t]]
    a = [x[2] for x in studies[t]]
    g = [y - x for x, y in zip(b, a)]
    main[t] = dict(n=len(a), before=st.mean(b), after=st.mean(a), sem_after=sem(a), sem_before=sem(b),
                   gain=st.mean(g), sem_gain=sem(g), up=sum(x > 0 for x in g), best=max(a), worst=min(a))
    m = main[t]
    lines.append(f"{NAME[t]:10s} n={m['n']:2d} before={m['before']:.1f} after={m['after']:.1f}+-{m['sem_after']:.2f} "
                 f"gain={m['gain']:+.1f}+-{m['sem_gain']:.2f} improved={m['up']}/{m['n']} "
                 f"best={m['best']:.1f} worst={m['worst']:.1f}")

fig, ax = plt.subplots(figsize=(5.5, 1.45))
for i, t in enumerate(TASKS):
    m = main[t]
    ax.bar(i - 0.19, m["before"], 0.36, color=GRAY, label="Before the study (empty playbook)" if i == 0 else None)
    ax.bar(i + 0.19, m["after"], 0.36, color=BLUE, label="After the study (own playbook)" if i == 0 else None)
    ax.errorbar([i - 0.19, i + 0.19], [m["before"], m["after"]], yerr=[m["sem_before"], m["sem_after"]],
                fmt="none", ecolor=DARK, elinewidth=0.7, capsize=1.5)
    xs = [i + 0.19 + 0.10 * ((k % 5) - 2) / 2 for k in range(m["n"])]
    ax.scatter(xs, [x[2] for x in studies[t]], s=4, color="white", edgecolor=DARK, linewidth=0.4, zorder=3,
               label="One study" if i == 0 else None)
    ax.text(i + 0.19, m["best"] + 1.2, f"{m['gain']:+.1f}", ha="center", va="bottom", fontsize=8, color=BLUE,
            fontweight="bold")
ax.set_xticks(range(len(TASKS)))
ax.set_xticklabels([f"{NAME[t]}\n{KIND[t]}\n{main[t]['n']} studies" for t in TASKS])
ax.set_ylabel("Exam accuracy (%)")
ax.set_ylim(40, 104)
ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), handlelength=1.2, columnspacing=1.2)
save(fig, "before_after")
plt.close(fig)

# ---- Catch-up: three runs without a playbook against one run with it ------------------------
catch = defaultdict(list)
for r in rows("catch-up.csv"):
    if r["series"].startswith("barebone") and r["study_or_repeat"].startswith("seed"):
        catch[r["task"]].append([float(r[f"after_run_{k}"]) for k in (1, 2, 3)])
lines.append("")
lines.append("CATCH-UP: task, baseline best-so-far after run 1/2/3 (mean +- sem of 3 repeats), playbook first run")
fig = plt.figure(figsize=(5.5, 2.05))
gs = fig.add_gridspec(2, 6, wspace=1.1, hspace=1.2)
axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
        fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])]
for ax, t in zip(axes, TASKS):
    runs = list(zip(*catch[t]))
    mean = [st.mean(v) for v in runs]
    err = [sem(v) for v in runs]
    m = main[t]
    ax.axhspan(m["after"] - m["sem_after"], m["after"] + m["sem_after"], color=LIGHT, lw=0)
    ax.axhline(m["after"], color=BLUE, lw=1.4)
    ax.errorbar([1, 2, 3], mean, yerr=err, color=DARK, marker="o", ms=3.5, lw=1.1, elinewidth=0.8, capsize=2)
    lo = min(min(a - b for a, b in zip(mean, err)), m["after"] - m["sem_after"])
    hi = max(max(a + b for a, b in zip(mean, err)), m["after"] + m["sem_after"])
    pad = 0.12 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(0.7, 3.3)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    ax.set_xticks([1, 2, 3])
    ax.set_title(NAME[t], fontsize=9, pad=4)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("Training runs")
    lines.append(f"{NAME[t]:10s} " + " ".join(f"{a:.1f}+-{b:.2f}" for a, b in zip(mean, err))
                 + f" | playbook {m['after']:.1f}+-{m['sem_after']:.2f}")
axes[0].set_ylabel("Exam accuracy (%)")
axes[3].set_ylabel("Exam accuracy (%)")
fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=1.4, label="With playbook: first training run"),
                    plt.Line2D([], [], color=DARK, marker="o", ms=3.5, lw=1.1,
                               label="No playbook: best score so far after 1, 2, 3 runs")],
           frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.94), handlelength=1.8,
           columnspacing=1.6)
save(fig, "catch_up")
plt.close(fig)

# ---- Learning curve: exam accuracy against practice rollouts --------------------------------
curve = defaultdict(lambda: defaultdict(list))
for r in rows("curve-all.csv"):
    curve[r["task"]][int(r["practice_rollouts"])].append(float(r["mean"]))
lines.append("")
lines.append("LEARNING CURVE: task, studies, then rollouts:mean")
fig = plt.figure(figsize=(5.5, 2.05))
gs = fig.add_gridspec(2, 6, wspace=1.1, hspace=1.2)
axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
        fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])]
for ax, t in zip(axes, TASKS):
    ks = sorted(curve[t])
    mean = [st.mean(curve[t][k]) for k in ks]
    err = [sem(curve[t][k]) for k in ks]
    n = len(curve[t][ks[0]])
    ax.fill_between(ks, [a - b for a, b in zip(mean, err)], [a + b for a, b in zip(mean, err)], color=LIGHT, lw=0)
    ax.plot(ks, mean, color=BLUE, marker="o", ms=3, lw=1.3)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    ax.set_title(f"{NAME[t]} ({n} studies)", fontsize=9, pad=4)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("Practice rollouts")
    lines.append(f"{NAME[t]:10s} n={n} " + " ".join(f"{k}:{a:.1f}" for k, a in zip(ks, mean)))
axes[0].set_ylabel("Exam accuracy (%)")
axes[3].set_ylabel("Exam accuracy (%)")
fig.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", ms=3, lw=1.3, label="Mean over studies"),
                    matplotlib.patches.Patch(color=LIGHT, label="$\\pm$ 1 standard error")],
           frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.94), handlelength=1.8,
           columnspacing=1.6)
save(fig, "learning_curve")
plt.close(fig)

# ---- Specificity: what kind of note helps --------------------------------------------------
spec = defaultdict(dict)
pooled = {}
for r in rows("specificity.csv"):
    if r["wording"].startswith("POOLED_BEFORE"):
        pooled[r["task"]] = float(r["before_mean"])
    elif r["study"].startswith("MEAN"):
        spec[r["task"]][r["wording"]] = float(r["after_mean"])
WORD = [("General rules", "General advice only", LIGHT), ("Rules with sizes", "General, numbers allowed", MID),
        ("Recipes", "No restriction (default)", BLUE)]
lines.append("")
lines.append("SPECIFICITY: task, pooled before, then gain for general / numbers allowed / unrestricted")
fig, ax = plt.subplots(figsize=(5.5, 1.4))
for i, t in enumerate(TASKS):
    out = []
    for j, (key, label, color) in enumerate(WORD):
        g = spec[t][key] - pooled[t]
        out.append(g)
        ax.bar(i + (j - 1) * 0.26, g, 0.24, color=color, label=label if i == 0 else None)
        ax.text(i + (j - 1) * 0.26, g + (0.25 if g >= 0 else -0.25), f"{g:+.1f}", ha="center",
                va="bottom" if g >= 0 else "top", fontsize=6.5, color=DARK)
    lines.append(f"{NAME[t]:10s} before={pooled[t]:.1f} " + " ".join(f"{g:+.1f}" for g in out))
ax.axhline(0, color=DARK, lw=0.6)
ax.set_xticks(range(len(TASKS)))
ax.set_xticklabels([NAME[t] for t in TASKS])
ax.set_ylabel("Gain in exam accuracy\nover no playbook (points)")
ax.set_ylim(-2, 13.5)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.98), handlelength=1.2, columnspacing=1.2,
          title="How the updater may write a note:", title_fontsize=8)
save(fig, "specificity")
plt.close(fig)

(OUT / "stats.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
