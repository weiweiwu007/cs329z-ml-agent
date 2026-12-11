"""Refresh live seed-one curves and draw each settled, audited seed cohort."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from v3_report import ARMS, TASKS, fingerprint, mean_curves, read_run
from v3_live_seed_figure import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    protocol = json.loads((study / "protocol.json").read_text())
    seed = protocol["seeds"][0]
    render(study, protocol, seed, args.out)
    for task in protocol["tasks"]:
        audits = [study / "supervision" / "audits" / f"{task}-seed-{seed}-{arm}.json" for arm in ARMS]
        if not all(path.is_file() and json.loads(path.read_text())["audit_passed"] for path in audits):
            continue
        runs = {}
        for arm in ARMS:
            path = study / "runs" / task / f"seed-{seed}" / arm / "summary.json"
            run = read_run(path, protocol["study_id"], fingerprint(protocol), task, seed, arm)
            runs[arm] = [run]
        if len({(r[0].steps[0], r[0].budget, r[0].metric) for r in runs.values()}) != 1:
            raise ValueError(f"{task}: arms differ in their starting point, budget or score")
        args.out.mkdir(parents=True, exist_ok=True)
        destination = args.out / f"{task}-seed-{seed}.png"
        if destination.exists():
            continue
        fig, ax = plt.subplots(figsize=(8.4, 5.2), layout="constrained")
        fig.suptitle(TASKS[task], x=0.02, ha="left", weight="bold", fontsize=18)
        ax.set_title(f"Seed {seed} only  ·  All four searches complete", loc="left", fontsize=10)
        ax.set_ylabel("Best completed validation accuracy (%)")
        mean_curves(ax, runs)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], ncol=2,
                  frameon=False, loc="upper left", bbox_to_anchor=(0, -0.19), fontsize=9)
        temporary = destination.with_suffix(".tmp")
        fig.savefig(temporary, format="png", dpi=170, bbox_inches="tight")
        temporary.replace(destination)
        plt.close(fig)
        print(destination, flush=True)


if __name__ == "__main__":
    main()
