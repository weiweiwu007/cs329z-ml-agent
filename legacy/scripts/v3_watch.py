"""Capture V3 GPU telemetry, completed searches and disk health."""
import argparse
import csv
import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    root = args.study.resolve()
    dst = root / "supervision"
    dst.mkdir(parents=True, exist_ok=True)
    seen = set()
    telemetry = dst / "telemetry.csv"
    with telemetry.open("a", buffering=1) as f:
        writer = csv.writer(f)
        if not telemetry.stat().st_size:
            writer.writerow(["utc","gpu","uuid","util_percent","memory_MiB","power_W",
                             "temperature_C","active","last_stage","epoch","free_GiB","review_count"])
        while True:
            stamp = datetime.now(timezone.utc).isoformat()
            status = load(dst / "monitor.json")
            records = {p.stem: load(p) for p in dst.glob("*-seed*.json")}
            review = [r for r in records.values() if r.get("status") == "needs_review"]
            for r in records.values():
                name = (r["task"],r["seed"],r["arm"],r["status"])
                if r["status"] in {"needs_review","completed"} and name not in seen:
                    seen.add(name)
                    print(stamp, *name, flush=True)
            cmd = ["nvidia-smi","--query-gpu=index,uuid,utilization.gpu,memory.used,power.draw,temperature.gpu","--format=csv,noheader,nounits"]
            q = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            for values in csv.reader(q.stdout.splitlines(),skipinitialspace=True):
                gpu=values[0].strip()
                active=status.get("running",{}).get(gpu,"")
                rec = records.get(active)
                mark = ""
                epoch = ""
                if rec and str(rec.get("gpu")) == gpu and rec.get("status") == "running":
                    p=root/"runs"/rec["task"]/f"seed-{rec['seed']}"/rec["arm"]
                    stages=sorted(p.glob("round-*/candidate-*/*-request.json"),key=lambda x:x.stat().st_mtime)
                    if stages:
                        stage=stages[-1]
                        mark=str(stage.relative_to(p))
                        stage_dir = stage.parent / stage.name.removesuffix("-request.json")
                        curve = stage_dir / "learning_curve.json"
                        if rec.get("recovery_permit") and not (stage_dir / "result.json").exists():
                            recovery = root / "provenance" / "resize-recovery" / rec["arm"]
                            case = load(recovery / "authorized.json").get("case", {})
                            if case.get("original_path") == str(stage_dir.relative_to(root)):
                                tail = recovery / "tail" / "learning_curve.json"
                                if tail.is_file():
                                    curve = tail
                                    mark = str(stage_dir.relative_to(p)) + " (resumed)"
                        data=load(curve)
                        if data:
                            epoch=data[-1]["epoch"]
                writer.writerow([stamp,*values,active,mark,epoch,round(shutil.disk_usage(root).free/2**30,2),len(review)])
            if (dst/"outcome.json").is_file():
                return
            time.sleep(20)


if __name__=="__main__":
    main()
