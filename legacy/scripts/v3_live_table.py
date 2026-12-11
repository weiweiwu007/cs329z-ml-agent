"""Show each A–D arm, including queued arms, from the local read-only study mirror."""
import argparse
import hashlib
import json
import time
from pathlib import Path

NAMES = {"covertype": "Covertype MLP", "sst2": "SST-2 transformer", "cifar100": "CIFAR-100 CNN"}
ARMS = {"A": "Plan once, train fully", "B": "Adapt, train fully", "C": "Plan once, screen", "D": "Adapt, screen"}


def load(path):
    return json.loads(path.read_text())


def starting_scores(artifacts, protocol):
    scores = {}
    for task, cfg in protocol["tasks"].items():
        for seed in protocol["seeds"]:
            if task == "covertype":
                p=artifacts/"provenance"/"baselines"/task/f"seed-{seed}"/"baseline"/"baseline.json"
            else:
                cohort = "text" if task == "sst2" else "cnn"
                p=artifacts.parent/"baseline-screen-20261118"/"remote"/"studies"/f"{cohort}-baselines-20261118"/"runs"/task/f"seed-{seed}"/"baseline"/"baseline.json"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == cfg["baseline_sha256"][str(seed)]
            scores[task,seed] = load(p)["result"]["metrics"]["accuracy"]
    return scores


def render(root, protocol, starting):
    source=root/"supervision"/"progress.json"
    snapshot=load(source)
    progress=snapshot["status"]
    results={r["run"]:r for r in progress["finished"]+progress["unfinished"]}
    finished={r["run"] for r in progress["finished"]}
    supervision = root / "supervision"
    monitor = load(supervision / "monitor.json") if (supervision / "monitor.json").is_file() else {}
    active = set(monitor.get("running", {}).values())
    held = dict(monitor.get("blocked", {}))
    idle_receipt = root / "provenance" / "resize-stop" / "verified-idle.json"
    if "blocked" not in monitor and idle_receipt.is_file():
        stop = load(idle_receipt)
        for item in stop["interrupted"]:
            _, task, seed_dir, arm, *_ = item["stage"].split("/")
            tag = f"{task}-{seed_dir.replace('-', '')}-{arm}"
            if monitor.get("updated", "") < stop["verified_at"]:
                active.discard(tag)
            if tag not in active:
                held.setdefault(tag, "awaiting resize recovery")
    rows=["# Validation accuracy gains across A–D","",
          f"Completed searches: {len(finished)} / {len(protocol['seeds'])*len(NAMES)*len(ARMS)}. Gains are percentage points from the same seed’s starting accuracy. “So far” marks an unfinished search.","",
          "A = plan once, train fully. B = adapt, train fully. C = plan once, screen. D = adapt, screen.",""]
    for seed in protocol["seeds"]:
        rows.extend([f"## Seed {seed}","","| Task | Starting accuracy | A | B | C | D |","|---|---:|---|---|---|---|"])
        for task,name in NAMES.items():
            start=starting[task,seed]
            cells=[]
            for arm in ARMS:
                key=f"{task}/seed-{seed}/{arm}"
                rec=results.get(key)
                tag = f"{task}-seed{seed}-{arm}"
                job=supervision/f"{tag}.json"
                status=load(job)["status"] if job.is_file() else "queued"
                if key in finished:
                    v=rec["best_score"]
                    cells.append(f"**{(v-start)*100:+.2f}** ({100*v:.2f}%)")
                    continue
                if status == "needs_review":
                    state = "Needs review"
                elif tag in active:
                    state = "Running"
                elif tag in held:
                    state = held[tag]
                elif status == "completed":
                    state = "Finished, awaiting score update"
                elif rec and "blocked" in monitor:
                    state = "Queued to resume"
                elif rec or status in {"running", "launching"}:
                    state = "Awaiting scheduler confirmation"
                else:
                    state = "Queued"
                if rec:
                    v = rec["best_score"]
                    state += f", **{(v-start)*100:+.2f}** ({100*v:.2f}%) so far"
                cells.append(state)
            rows.append("| "+" | ".join([name,f"{start*100:.2f}%",*cells])+" |")
        rows.append("")
    rows.extend(["The final plots average the same three seeds for all four designs. [GPU status](LIVE.md)"])
    if (root/"reports/combined/index.html").exists():
        rows.append("\n[Final figures and comparisons](reports/combined/index.html)")
    return "\n".join(rows)+"\n"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--protocol",type=Path,required=True)
    cli.add_argument("--watch",action="store_true")
    args=cli.parse_args()
    proto=load(args.protocol)
    scores=starting_scores(args.root,proto)
    previous=None
    while True:
        content=render(args.root,proto,scores)
        if content!=previous:
            tmp=args.root/"ABCD.tmp"
            tmp.write_text(content)
            tmp.replace(args.root/"ABCD.md")
            previous=content
        if not args.watch or (args.root/"reports/combined/index.html").exists():
            return
        time.sleep(40)


if __name__=="__main__":
    main()
