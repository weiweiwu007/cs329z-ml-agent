"""Plot committed seed-one scores up to each workflow's last settled training charge."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from v3_report import ARMS, TASKS, fingerprint, metric_name, plt, read_run, require


def seed_baseline(cfg, seed):
    path = Path(cfg["baseline_dir"].format(seed=seed)) / "baseline.json"
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == cfg["baseline_sha256"][str(seed)],
            f"Starting model receipt differs for {path}")
    record = json.loads(data)
    require(record["kind"] == "shared_baseline" and record["seed"] == seed
            and record["result"]["status"] == "completed", f"Incomplete baseline: {path}")
    metric = record["metric"]
    return metric, record["result"]["metrics"][metric]


def observed(run):
    """One horizontal step per observed improvement; the last point is actual charged time."""
    points = [(sec / 60, 100 * score) for sec, score in run.steps]
    last = run.rows[-1]["cumulative_seconds"] / 60
    if last > points[-1][0]:
        points.append((last, points[-1][1]))
    return points


def state(study, task, seed, arm, run, monitor):
    name = f"{task}-seed{seed}-{arm}"
    if run and run.stop:
        return "Complete"
    if name in monitor.get("blocked", {}):
        return "On hold"
    if name in monitor.get("running", {}).values():
        return "Running"
    receipt = study / "supervision" / (name + ".json")
    if receipt.exists():
        claim = json.loads(receipt.read_text())["status"]
        return {"running": "Running", "launching": "Starting", "needs_review": "On hold"}.get(claim, "Waiting")
    return "Pending"


def render(study, protocol, seed, out):
    study_hash = fingerprint(protocol)
    mon = study / "supervision/monitor.json"
    monitor = json.loads(mon.read_text()) if mon.exists() else {}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.7))
    fig.subplots_adjust(left=.068, right=.978, top=.755, bottom=.405, wspace=.22)
    fig.text(.03,.965,"How far has each workflow improved the starting model?",
             ha="left",va="top",fontsize=21,fontweight="bold",color="#213037")
    fig.text(.031,.895,
             f"Seed {seed} only. Each line stops at the last settled training charge. Open markers show the last observed best score.",
             fontsize=10.5,color="#45575F")
    handles = [Line2D([], [], color=color, ls=ls, lw=2.4, label=f"{arm}  {label}")
               for arm,(label,color,ls) in ARMS.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.024,.872), ncol=4,
               frameon=False, fontsize=9.5, columnspacing=2.1, handlelength=3.2)
    records = {}
    for ax, task in zip(axes, ("covertype", "cifar100", "sst2"), strict=True):
        cfg=protocol["tasks"][task]
        metric, baseline=seed_baseline(cfg, seed)
        budget=cfg["budget_seconds"]/60
        ends, scores, data = [budget], [100 * baseline], []
        for arm, (_, color, line) in ARMS.items():
            path = study / "runs" / task / f"seed-{seed}" / arm / "summary.json"
            run = read_run(path, protocol["study_id"], study_hash, task, seed, arm,
                           allow_partial=True) if path.is_file() else None
            status = state(study, task, seed, arm, run, monitor)
            if run:
                require(run.steps[0] == (0, baseline) and run.metric == metric
                        and run.budget == cfg["budget_seconds"], f"{task}/{arm}: different starting point or budget")
                points = observed(run)
                x, y = points[-1]
                if x > 0:
                    ax.step(*zip(*points), where="post", color=color, ls=line, lw=2.05)
                    ax.scatter(x, y, color="white", edgecolor=color, s=35, lw=1.5, zorder=5)
                ends.append(x)
                scores += [p[1] for p in points]
                measured = len(run.rows) > 1
            else:
                x, y, measured = 0, 100 * baseline, False
            data.append((arm, color, status, x, y, measured))
            records[f"{task}/{arm}"] = (status, x, y, measured)
        ax.scatter(0, 100*baseline, marker="D", color="#26383F", s=32, zorder=7, clip_on=False)
        ax.axvline(budget, color="#88959B", ls=(0,(2,2)), lw=.9, zorder=0)
        ax.set_xlim(-.016 * max(ends), 1.035 * max(ends))
        pad = max(.12, .15 * (max(scores)-min(scores)))
        ax.set_ylim(min(scores)-pad, max(scores)+pad)
        ax.grid(axis="y", color="#DFE5E8", lw=.7)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#ADB8BD")
        ax.tick_params(colors="#45565E", labelsize=8.5, length=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.set_title(TASKS[task], loc="left", fontsize=13, fontweight="bold", pad=19)
        ax.text(0,1.015,f"Start {100*baseline:.2f}%   ·   Budget {budget:g} min",
                transform=ax.transAxes, fontsize=8.8, color="#596971")
        ax.set_xlabel("Charged GPU minutes",fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel(f"Best validation {metric_name(metric)} (%)",fontsize=9)
        bounds = ax.get_position()
        x0, width = bounds.x0, bounds.width
        for i, (arm, color, status, minutes, best, measured) in enumerate(data):
            yy=.272-i*.046
            fig.text(x0, yy, arm, color=color, fontsize=9.5, fontweight="bold")
            fig.text(x0+.07*width, yy, status, color="#41515A", fontsize=9)
            outcome = f"{minutes:.1f} min   {best:.2f}%" if measured else "No settled stage"
            fig.text(x0+.985*width, yy, outcome, ha="right", color="#34474E", fontsize=9)
    sampled = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fig.text(.031,.041,
             f"◆ Shared starting model. Only completed in-budget models can raise a line. Dotted vertical lines mark budgets.    {sampled}",
             fontsize=9, color="#52636B")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, prefix=".live-seed-", suffix=".png", delete=False) as temp:
        filename = Path(temp.name)
    try:
        fig.savefig(filename, dpi=170, format="png")
        os.chmod(filename,0o644)
        filename.replace(out / f"live-seed-{seed}.png")
    finally:
        plt.close(fig)
        filename.unlink(missing_ok=True)
    return records
