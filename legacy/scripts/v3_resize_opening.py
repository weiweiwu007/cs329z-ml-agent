"""Start one of the four new, explicitly assigned studies after the user-requested resize."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import traceback

def utc():
    return datetime.now(timezone.utc).isoformat()

def main():
    gpu=int(sys.argv[1]); task,arm=[("covertype","A"),("covertype","C"),("cifar100","A"),("cifar100","C")][gpu]
    os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu)
    from rsi_ml.v3_controller import run
    root=Path("studies/v3-plan-screen-20261123").resolve()
    if (root/"HOLD_NEW_JOBS").exists(): raise RuntimeError("Admission on hold")
    name=f"{task}-seed1-{arm}"
    path=root/"supervision"/(name+".json")
    if (root/"runs"/task/"seed-1"/arm).exists(): raise RuntimeError("Opening run previously created")
    rec={"status":"running","started":utc(),"gpu":gpu,"task":task,"seed":1,"arm":arm,"pid":os.getpid(),"launcher":"resize-opening"}
    with path.open("x") as f: json.dump(rec,f)
    code=1
    try:
        result=run(SimpleNamespace(protocol=Path("configs/study/v3-plan-screen-20261123.json"),out=root,task=task,seed=1,arm=arm,gpu=gpu,env_file=Path("/home/.config/rsi_ml/api.env"),execute=True,plan_only=False))
        if not result.get("completed"): raise RuntimeError("Missing completion receipt")
        code=0
    except BaseException:
        traceback.print_exc()
    rec.update(status="completed" if code==0 else "needs_review",exit_code=code,finished=utc())
    tmp=path.with_suffix(".resize-tmp"); tmp.write_text(json.dumps(rec,indent=2)); tmp.replace(path)
    return code

if __name__=="__main__":
    sys.exit(main())
