"""Mirror sealed V3 arms sequentially to the local content-addressed archive."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root", type=Path, required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--host-key-alias", required=True)
    p.add_argument("--remote-root", required=True)
    p.add_argument("--remote-python", required=True)
    p.add_argument("--remote-script", required=True)
    p.add_argument("--reserve-gib", type=float, required=True)
    a=p.parse_args()
    root=a.artifact_root.resolve()
    store=root/"cold-store"
    logs=root/"provenance"/"cold-transfers"
    logs.mkdir(parents=True,exist_ok=True)
    while True:
        done={json.loads(s.read_text())["arm"] for s in (store/"snapshots").glob("*.json")}
        snapshot=json.loads((root/"supervision"/"progress.json").read_text())["status"]
        backlog=[r["run"] for r in snapshot["finished"] if r["run"] not in done]
        if not backlog:
            if len(done)==36:
                return
            time.sleep(45)
            continue
        if shutil.disk_usage(root).free/2**30 < a.reserve_gib + 1:
            print("Archive storage reserve reached; remaining raw data persists on the VM",flush=True)
            return
        arm=backlog[0]
        cmd=[sys.executable,"scripts/v3_archive.py","backup","--host",a.host,
             "--host-key-alias",a.host_key_alias,"--python",a.remote_python,"--remote-script",a.remote_script,
             "--root",a.remote_root,"--arm",arm,"--store",str(store),"--reserve-gib",str(a.reserve_gib)]
        with (logs/(arm.replace("/","-")+".log")).open("a") as log:
            rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc:
            print(f"Archive needs review: {arm}, exit {rc}",flush=True)
            return
        print("Archived "+arm,flush=True)


if __name__=="__main__":
    main()
