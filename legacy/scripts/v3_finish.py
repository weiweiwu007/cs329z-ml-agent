"""Generate reports at full cohorts and keep a small independent status record until completion."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def atomic(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(payload)
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--reports", type=Path, required=True)
    a=ap.parse_args()
    study=a.study.resolve()
    reports=a.reports.resolve()
    reports.mkdir(parents=True,exist_ok=True)
    sup=study/"supervision"
    audits = sup / "audits"
    audits.mkdir(parents=True, exist_ok=True)
    protocol=json.loads((study/"protocol.json").read_text())
    while True:
        out=subprocess.run([sys.executable,"scripts/v3_audit.py","--study",str(study)],capture_output=True,text=True)
        if out.returncode:
            print(out.stderr,flush=True)
            time.sleep(30)
            continue
        status=json.loads(out.stdout)
        atomic(sup/"progress.json",out.stdout)
        finished=status["status"]["finished"]
        for entry in finished:
            arm = entry["run"]
            receipt = audits / (arm.replace("/", "-") + ".json")
            if receipt.exists():
                continue
            result = subprocess.run(
                [sys.executable, "scripts/v3_audit.py", "--study", str(study), "--run", arm],
                capture_output=True, text=True,
            )
            try:
                verification = json.loads(result.stdout)
                if "audit_passed" not in verification:
                    raise ValueError("Missing audit outcome")
            except (ValueError, TypeError):
                print(f"Audit could not finish for {arm}: {result.stderr.strip()}", flush=True)
                continue
            atomic(receipt, result.stdout)
            if not verification["audit_passed"]:
                print(f"Audit needs review for {arm}: {verification['errors']}", flush=True)
        n=len(finished)
        free=shutil.disk_usage(study).free/2**30
        if n and (n % 4 == 0 or free < 30 or n == len(protocol["tasks"])*len(protocol["seeds"])*len(protocol["arms"])):
            manifest=sup/f"storage-{n:02d}.jsonl"
            if not manifest.exists():
                with (sup / f"storage-{n:02d}.log").open("a") as log:
                    compact=subprocess.run([sys.executable,"scripts/v3_compact.py","--root",str(study),"--execute","--manifest",str(manifest)],stdout=log,stderr=subprocess.STDOUT)
                    print(f"Sealed storage pass {n}: {compact.returncode}",flush=True)
        for task in protocol["tasks"]:
            subset=[v for v in finished if v["run"].startswith(task+"/")]
            target=reports/task
            cleared = all((audits / (r["run"].replace("/", "-") + ".json")).is_file() and
                          json.loads((audits / (r["run"].replace("/", "-") + ".json")).read_text())["audit_passed"]
                          for r in subset)
            if len(subset)==len(protocol["seeds"])*len(protocol["arms"]) and cleared and not (target/"index.html").is_file():
                subprocess.run([sys.executable,"scripts/v3_report.py","--study",str(study),"--out",str(target),"--task",task],check=True)
        if (sup/"outcome.json").exists():
            report=json.loads((sup/"outcome.json").read_text())
            if not report["all_complete"]:
                print("Controller review required",report,flush=True)
                return 2
            audit=subprocess.run([sys.executable,"scripts/v3_audit.py","--study",str(study),"--final"],capture_output=True,text=True)
            atomic(sup/"final-audit.json",audit.stdout)
            if audit.returncode:
                print("Final audit needs review",audit.stderr,flush=True)
                return 2
            subprocess.run([sys.executable,"scripts/v3_report.py","--study",str(study),"--out",str(reports/"combined")],check=True)
            print("All cohorts reported and audited",flush=True)
            return 0
        time.sleep(45)


if __name__=="__main__":
    sys.exit(main())
