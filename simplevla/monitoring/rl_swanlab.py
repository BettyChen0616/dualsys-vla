"""Observe an existing RL run without changing or restarting its trainer."""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def hardware(gpus):
    output = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw',
        '--format=csv,noheader,nounits'], text=True, timeout=10)
    result = {}
    for row in output.splitlines():
        index, used, total, utilization, power = row.split(',')
        if int(index) not in gpus: continue
        prefix = f'hardware/gpu{int(index)}'
        for key, value, scale in [('memory_used_gib',used,1024),('memory_total_gib',total,1024),
                                  ('utilization_pct',utilization,1),('power_w',power,1)]:
            try: result[f'{prefix}/{key}'] = float(value) / scale
            except ValueError: pass
    mem = {line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
    result['hardware/host_memory_used_gib'] = (mem['MemTotal']-mem['MemAvailable']) / 1024**2
    return result


def committed_rows(root, checkpoint, published):
    pointer = checkpoint / 'latest_checkpointed_iteration.txt'
    latest = int(pointer.read_text()) if pointer.exists() else 0
    candidates = {int(p.stem.split('-')[-1]):p for p in (root/'metrics').glob('step-*.json')}
    saved = checkpoint / f'global_step_{latest}/metrics.json'
    if saved.exists(): candidates.setdefault(latest,saved)
    for step, path in sorted(candidates.items()):
        if published < step <= latest:
            row = read(path)
            if row['step'] != step: raise ValueError(f'Metrics step mismatch: {path}')
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--interval',type=float,default=5)
    parser.add_argument('--hours',type=float,default=6)
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    root = args.run_dir.resolve()
    config = read(root/'resolved_config.json')
    checkpoint = Path(config['trainer']['default_local_dir'])
    gpus = config['simplevla']['gpus']
    if args.dry_run:
        print(json.dumps({'hardware':hardware(gpus),'committed_metrics':len(list(committed_rows(root,checkpoint,0)))},indent=2))
        return
    lock = (root/'.swanlab-monitor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity_file = root/'swanlab_monitor.json'
    state = read(identity_file, {'id':uuid.uuid4().hex,'tick':0,'published_step':0,'started_unix':time.time()})
    write(identity_file,state)
    import swanlab
    run = swanlab.init(project='simplevla-rl-verl',name=root.name+'-monitor',
        id=state['id'],resume='allow',mode='online',on_online_error='raise',
        log_dir=str(root/'swanlog-monitor'),
        description='3090 infra debugging: physical GPU memory and committed GRPO metrics.',
        config={'run_id':root.name,'model':config['actor_rollout_ref']['model']['path'],
                'gpus':gpus,'interval_s':args.interval,'hardware_step':'sample index',
                'training_step':'committed GRPO outer step','batch_size':config['data']['train_batch_size'],
                'rollout_n':config['actor_rollout_ref']['rollout']['n']})
    state.update(url=run.url,pid=os.getpid(),status='running')
    write(identity_file,state)
    print(json.dumps({'url':run.url,'pid':os.getpid()}),flush=True)
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    deadline = time.monotonic()+args.hours*3600
    try:
        with (root/'hardware-monitor.jsonl').open('a',buffering=1) as journal:
            while not stopping and time.monotonic()<deadline and not (root/'STOP_SWANLAB_MONITOR').exists():
                state['tick'] += 1
                metrics = hardware(gpus)
                metrics['hardware/elapsed_minutes'] = (time.time()-state['started_unix'])/60
                status = read(root/'debug_status.json',{})
                stage = status.get('test',status.get('stage','unknown'))
                for phase in ('hybrid','environment','recovery','seal','online_two_step_debug','stopped_on_error'):
                    metrics[f'phase/{phase}'] = int(stage==phase)
                now = datetime.now(timezone(timedelta(hours=8))).isoformat()
                journal.write(json.dumps({'time_beijing':now,'tick':state['tick'],'stage':stage,'data':metrics})+'\n')
                swanlab.log(metrics,step=state['tick'])
                for row in committed_rows(root,checkpoint,state['published_step']):
                    data = {k:v for k,v in row['data'].items() if isinstance(v,(int,float)) and math.isfinite(v)}
                    data['training/global_step'] = row['step']
                    swanlab.log(data,step=row['step'])
                    state['published_step'] = row['step']
                state.update(last_time_beijing=now,stage=stage)
                write(identity_file,state)
                if status.get('stage')=='two_step_debug_completed': break
                time.sleep(args.interval)
        state['status'] = 'finished'
    except BaseException:
        state['status'] = 'error'
        raise
    finally:
        write(identity_file,state)
        run.finish(state='crashed' if state['status']=='error' else 'success')


if __name__=='__main__':main()
