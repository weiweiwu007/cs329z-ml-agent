"""Keep a local read-only view of the live VM, including the final audited reports."""
import argparse
import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path


def lane_rows(monitor, telemetry):
    sample = {}
    sample_time = None
    with telemetry.open() as stream:
        for row in csv.DictReader(stream):
            if row["utc"] != sample_time:
                sample = {}
                sample_time = row["utc"]
            sample[row["gpu"]] = row
    running = monitor["running"]
    lanes = monitor.get("gpus")
    if lanes is None:
        lanes = set(running) | set(sample)
    if sample_time and abs((datetime.fromisoformat(monitor["updated"]) -
                            datetime.fromisoformat(sample_time)).total_seconds()) > 90:
        sample = {}
    rows = []
    for gpu in sorted(map(str, lanes), key=int):
        row = sample.get(gpu, {})
        assigned = running.get(gpu, "")
        matched = row if assigned and row.get("active") == assigned else {}
        use = row.get("util_percent", "").strip()
        use = use + "%" if use.isnumeric() else "awaiting sample"
        rows.append(f"| {gpu} | {assigned or 'idle'} | {matched.get('last_stage','')} | {matched.get('epoch','')} | {use} |")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--remote",required=True)
    p.add_argument("--ssh",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    base=":".join(args.remote.split(":")[:-1])+":"
    remote=args.remote[len(base):].rstrip("/")
    out=args.out.resolve()
    live=out/"supervision"
    live.mkdir(parents=True,exist_ok=True)
    src = base+remote+"/studies/v3-plan-screen-20261123/supervision/"
    seen=set()
    while True:
        cmd=["rsync","-at","--timeout=45","-e",args.ssh,"--include=audits/","--include=*.json","--include=*.csv","--exclude=*",src,str(live)+"/"]
        try:
            rc=subprocess.run(cmd,timeout=120,check=False).returncode
            if rc:
                raise RuntimeError(f"SSH mirror exit {rc}")
            status=json.loads((live/"progress.json").read_text())["status"]
            monitor=json.loads((live/"monitor.json").read_text())
            done=status["finished"]
            failed=[json.loads(j.read_text()) for j in live.glob('*-seed*.json') if json.loads(j.read_text())["status"]=="needs_review"]
            rows=["# CS329Z experiment status","",f"Last scheduler sample (UTC): {monitor['updated']}", "",
                f"Completed searches: {len(done)} of 36. {len(failed)} need review. Persistent space free: {monitor['disk_free_gib']:.1f} GiB.","",
                "| GPU | Assigned search | Last recorded stage | Epoch | Latest sampled GPU use |","|---|---|---|---:|---:|"]
            rows.extend(lane_rows(monitor, live/"telemetry.csv"))
            audits = {p.stem: json.loads(p.read_text()) for p in (live / "audits").glob("*.json")}
            rejected = [key for key, rec in audits.items() if not rec.get("audit_passed")]
            rows.extend(["", f"Raw-output audits passed: {len(audits) - len(rejected)} of {len(done)} completed searches."])
            if rejected:
                rows.append("Audit review needed for " + ", ".join(sorted(rejected)) + ".")
            if monitor.get("blocked"):
                rows.extend(["", "Waiting for recovery or review", ""])
                for name, reason in sorted(monitor["blocked"].items()):
                    rows.append(f"- {name} — {reason}")
            rows.extend(["","Scores below are **individual completed searches**, not across-seed comparisons.","","| Task / seed / arm | Best validation accuracy | New charged seconds |","|---|---:|---:|"])
            for r in done:
                rows.append(f"| {r['run']} | {100*r['best_score']:.2f}% | {r['charged_seconds']:.1f} |")
            if (out/"reports/first-seed/live-seed-1.png").is_file():
                rows.extend(["", "[Live seed 1 curves across all three tasks](reports/first-seed/live-seed-1.png)"])
            tmp=out/"LIVE.tmp"
            tmp.write_text("\n".join(rows)+"\n")
            tmp.replace(out/"LIVE.md")
            for item in [*(r["run"] for r in done),*(f"REVIEW {r['task']}/{r['seed']}/{r['arm']}" for r in failed),*(["STORAGE HOLD"] if monitor["holding_new_jobs"] else [])]:
                if item not in seen:
                    print(item,flush=True)
                    seen.add(item)
            filters = [] if (live/"outcome.json").exists() or len(done)>=12 else [
                "--include=/first-seed/", "--include=/first-seed/**", "--exclude=*",
            ]
            subprocess.run(["rsync","-at","-e",args.ssh,*filters,base+remote+"/reports/",str(out/"reports")+"/"],timeout=120,check=True)
            if (out/"reports/combined/index.html").is_file() and (live/"final-audit.json").is_file():
                print("FINISHED",flush=True)
                return
            if (live/"outcome.json").exists() and not json.loads((live/"outcome.json").read_text())["all_complete"]:
                print("QUEUE ENDED WITH AN UNRESOLVED ARM",flush=True)
                return
        except (OSError,RuntimeError,KeyError,ValueError,subprocess.SubprocessError) as e:
            print(f"Mirror will retry: {e}",flush=True)
        time.sleep(45)


if __name__=="__main__":
    main()
