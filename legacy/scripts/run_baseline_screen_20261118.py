"""Execute only the nine authorized baselines on the supplied two-GPU VM."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from rsi_ml.storage import environment, now, read_json, write_json
from rsi_ml.study import job_action, run_stage, stage_jobs
from rsi_ml.tasks.mlp import file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', choices=('text', 'cnn'), required=True)
    args = parser.parse_args()
    root = Path('/home/ml-agent-baselines-20261118')
    study = root / f'studies/{args.batch}-baselines-20261118'
    provenance = root / 'provenance' / args.batch
    provenance.mkdir(parents=True, exist_ok=True)
    tasks = ('sst2', 'mrpc') if args.batch == 'text' else ('cifar100',)
    expected = {(task, seed) for task in tasks for seed in (1, 2, 3)}
    jobs = stage_jobs(study, 'baselines')
    assert {(job.task_id, job.seed) for job in jobs} == expected and len(jobs) == len(expected)
    assert read_json(study / 'study.json')['stages'] == ['baselines']
    assert all(job_action(job) == 'start' for job in jobs), 'Never retry partial training automatically'
    assert shutil.disk_usage(root).free >= 20 * 1024**3
    env = environment()
    devices = env['hardware']['cuda_devices']
    assert len(devices) == 2 and all('L4' in device['name'] for device in devices)
    record = {
        'started': now(), 'scope': 'nine_baselines_only', 'batch': args.batch, 'gpus': ['0', '1'],
        'jobs': [job.job_id for job in jobs], 'environment': env,
        'free_disk_bytes': shutil.disk_usage(root).free,
        'inputs': {
            str(path.relative_to(root)): file_hash(path)
            for directory in ('src', 'configs', 'scripts')
            for path in sorted((root / directory).rglob('*'))
            if path.is_file() and '__pycache__' not in path.parts
        },
    }
    write_json(provenance / 'execution.json', record)
    telemetry = (provenance / 'gpu_telemetry.csv').open('x')
    monitor = subprocess.Popen([
        'nvidia-smi', '--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,temperature.gpu,power.draw',
        '--format=csv', '-l', '10',
    ], stdout=telemetry, stderr=subprocess.STDOUT)
    start = time.monotonic()
    try:
        result = run_stage(
            study, 'baselines', gpus=['0', '1'], cpu_slots=0, jobs_per_gpu=1,
            guard=lambda: None if shutil.disk_usage(root).free >= 20 * 1024**3 else 'Less than 20 GiB free',
        )
        record.update(finished=now(), wall_seconds=time.monotonic() - start, result=result)
        write_json(provenance / 'execution.json', record)
        print(json.dumps(result, indent=2), flush=True)
    finally:
        monitor.terminate()
        monitor.wait(timeout=15)
        telemetry.close()


if __name__ == '__main__':
    main()
