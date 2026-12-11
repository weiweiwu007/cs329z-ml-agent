"""Exactly three compatible Covertype baselines; no agent or test-scoring stage."""
from pathlib import Path
import json
import shutil
import time
from rsi_ml.study import build_study, stage_jobs, job_action, run_stage
from rsi_ml.storage import environment, now, write_json

root=Path('/home/ml-agent-v2-20261119')
out=root/'studies/covertype-baselines-v2-20261119'
config=root/'configs/study/covertype-baselines-v2-20261119.json'
assert not out.exists(), 'Never overwrite a baseline study'
assert shutil.disk_usage(root).free>20*2**30
study=build_study(config,Path('/home/ml-agent/data'),out)
assert study['stages']==['baselines']
jobs=stage_jobs(out,'baselines')
assert {(j.task_id,j.seed) for j in jobs}=={('covertype',s) for s in (1,2,3)}
assert all(job_action(j)=='start' for j in jobs)
record={'started':now(),'scope':'three_covertype_baselines_only','reason':'Historical L4 GPU-memory identity differs; keep same data and5-epoch recipe on current hardware','environment':environment()}
write_json(root/'provenance/covertype_baselines_execution.json',record)
start=time.monotonic()
result=run_stage(out,'baselines',gpus=['0','1'],cpu_slots=0,jobs_per_gpu=1,guard=lambda:None if shutil.disk_usage(root).free>20*2**30 else 'Low disk')
record.update(finished=now(),wall_seconds=time.monotonic()-start,result=result)
write_json(root/'provenance/covertype_baselines_execution.json',record)
print(json.dumps(record['result'],indent=2),flush=True)
assert result['completed']==3 and not result['failed'] and not result['held']
