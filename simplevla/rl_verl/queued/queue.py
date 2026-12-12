"""Wait without touching GPUs, then launch once on the four requested idle devices."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def process_identity(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except FileNotFoundError:
        return None


def gpu_ready(rows, applications):
    selected = {int(row[0]): row for row in rows if int(row[0]) in (0,1,2,3)}
    if set(selected) != {0,1,2,3}:
        return False
    uuids = {row[1] for row in selected.values()}
    return (all(int(row[2]) <= 512 and int(row[3]) < 10 for row in selected.values())
            and not any(row[0] in uuids for row in applications))


def resources(plan):
    query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    rows = [[x.strip() for x in line.split(',')] for line in query.splitlines() if line.strip()]
    query = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    apps = [[x.strip() for x in line.split(',')] for line in query.splitlines() if line.strip()]
    blockers = [p['pid'] for p in plan.get('wait_for_processes', [])
                if process_identity(p['pid']) == p['start_ticks']]
    details = dict(gpus=[r for r in rows if int(r[0]) in (0,1,2,3)], blocker_pids=blockers)
    if not gpu_ready(rows, apps) or blockers:
        return False, details
    for port in (19314,19321,19500,19514,19521):
        with socket.socket() as s:
            try:
                s.bind(('127.0.0.1', port))
            except OSError:
                return False, dict(**details, occupied_port=port)
    free = shutil.disk_usage(plan['checkpoint_root']).free
    details['filesystem_free_bytes'] = free
    return free >= 10*2**30, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = args.run_dir
    plan = json.loads((root/'queue_plan.json').read_text())
    if args.check:
        ready, details = resources(plan)
        print(json.dumps(dict(ready=ready, **details), indent=2))
        return
    with (root/'.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(pid=os.getpid(), started_beijing=now(), stage='waiting_for_gpus',
                     gpus=[0,1,2,3], run_id=root.name, total_steps=100)
        child = None
        def status(stage, **details):
            state.update(stage=stage, updated_beijing=now(), **details)
            write(root/'queue_status.json', state)
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            while True:
                idle = 0
                while True:
                    try:
                        ready, details = resources(plan)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        ready, details = False, dict(resource_query_error=repr(exc))
                    idle = idle+1 if ready else 0
                    status('waiting_for_gpus', idle_checks=idle, resources=details)
                    if idle >= 3:
                        break
                    time.sleep(30)
                with (root/'train.log').open('a') as log:
                    child = subprocess.Popen(plan['command'], cwd=plan['project_root'],
                        env={**os.environ, 'CUDA_VISIBLE_DEVICES':'0,1,2,3', 'PYTHONDONTWRITEBYTECODE':'1'},
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    status('training', child_pid=child.pid, child_start_ticks=process_identity(child.pid))
                    while child.poll() is None:
                        status('training')
                        time.sleep(30)
                if child.returncode != 75:
                    break
                status('waiting_for_gpus', reason='GPUs became busy during preflight; no updates performed')
            process = root/'process.json'
            completed = process.exists() and json.loads(process.read_text()).get('status') == 'complete'
            status('completed' if child.returncode == 0 and completed else 'failed', exit_code=child.returncode)
        except KeyboardInterrupt:
            status('supervisor_stopped_training_continues' if child and child.poll() is None else 'cancelled')
        except BaseException as exc:
            status('failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
