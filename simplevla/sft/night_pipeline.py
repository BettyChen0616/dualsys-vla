"""Resumable epoch SFT, optional LIBERO-160 validation, and follow-up SFT jobs."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from simplevla.eval.contract import ROOT, read_cells, read_result, write_json
from simplevla.eval.serve import check_endpoints, stop_owned
from simplevla.sft.checkpoints import verify_model


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def prune(run):
    """Retain every main epoch model and only the newest resumable optimizer."""
    out, root = Path(run['out']), Path(run['checkpoint_dir']).resolve()
    states = [read_result(p) for p in sorted(out.glob('epoch-*.json'))
              if not p.name.endswith('.archived.json')]
    if not states:
        return
    paths = [Path(s['checkpoint']) for s in states]
    for path in paths:
        if path.is_symlink() or path.resolve().parent != root:
            raise ValueError(f'unowned checkpoint {path}')
        verify_model(path)
    latest = paths[-1]
    if not (latest/'trainer_state.json').is_file():
        raise ValueError('newest checkpoint is incomplete')
    if run.get('deepspeed_config'):
        tag = (latest/'latest').read_text().strip()
        state_dir = latest/tag
        if state_dir.is_symlink() or state_dir.parent != latest or not tag.startswith('global_step'):
            raise ValueError('invalid ZeRO state directory')
        if len(list(state_dir.glob('*optim_states.pt'))) != len(run['train_gpus']):
            raise ValueError('missing newest optimizer shards')
        if not list(state_dir.glob('*model_states.pt')):
            raise ValueError('missing newest master state')
    elif not (latest/'optimizer.pt').is_file():
        raise ValueError('missing newest optimizer')
    for path in paths[:-1]:
        for d in path.glob('global_step*'):
            if d.is_symlink() or not d.is_dir():
                raise ValueError('unsafe checkpoint directory')
            shutil.rmtree(d)
        for name in ('optimizer.pt', 'latest'):
            f = path/name
            if f.is_file() and not f.is_symlink():
                f.unlink()
    # Follow-up runs can retain fewer model snapshots; main runs keep all 20.
    keep = run.get('keep_models', run['epochs'])
    for state, path in list(zip(states, paths))[:-keep]:
        shutil.rmtree(path)
        marker = out / f"epoch-{state['requested_epoch']:03d}.json"
        marker.rename(marker.with_suffix('.archived.json'))
    write_json(out/'retention.json', dict(latest_resumable=str(latest), keep_models=keep,
                                         optimizer_policy='latest_only'))


class Pipeline:
    def __init__(self, settings):
        self.settings = settings.resolve()
        self.run = json.loads(self.settings.read_text())
        self.out = Path(self.run['out'])
        self.out.mkdir(parents=True, exist_ok=True)
        self.env = {**os.environ, 'PYTHONPATH':str(ROOT)+os.pathsep+str(ROOT/'rpent'),
                    'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONUNBUFFERED':'1',
                    'TOKENIZERS_PARALLELISM':'false', 'OMP_NUM_THREADS':'4',
                    'MKL_NUM_THREADS':'4', 'OPENBLAS_NUM_THREADS':'4',
                    'NCCL_P2P_DISABLE':'1', 'NCCL_IB_DISABLE':'1',
                    'TRITON_CACHE_DIR':self.run['triton_cache'],
                    'CUDA_MODULE_LOADING':'LAZY', 'NO_PROXY':'localhost,127.0.0.1',
                    'no_proxy':'localhost,127.0.0.1',
                    '__EGL_VENDOR_LIBRARY_FILENAMES':os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES', '/usr/share/glvnd/egl_vendor.d/10_nvidia.json')}
        if self.run.get('recipe') == 'a800-sft554':
            for name in ('NCCL_P2P_DISABLE', 'NCCL_IB_DISABLE'):
                if name not in os.environ:
                    self.env.pop(name, None)
                else:
                    self.env[name] = os.environ[name]
        self.env.pop('CUDA_VISIBLE_DEVICES', None)
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)

    def stop(self, *_):
        Path(self.run['stop_files'][-1]).touch()

    def stopped(self):
        return any(Path(p).exists() for p in self.run['stop_files'])

    def status(self, stage, **extra):
        state = dict(stage=stage, pid=os.getpid(), time_beijing=stamp(),
                     settings=str(self.settings), **extra)
        write_json(self.out/'status.json', state)
        print(json.dumps(state), flush=True)

    def execute(self, command, log, env=None, training=False):
        with log.open('a') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env or self.env,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(self.out/'active_process.json', dict(pid=child.pid, command=command,
                                                       log=str(log), training=training))
        try:
            while child.poll() is None:
                if self.stopped() and not training:
                    stop_owned(child)
                    return False
                time.sleep(2)
            if child.returncode:
                raise RuntimeError(f'child exited {child.returncode}; see {log}')
            return not self.stopped()
        except BaseException:
            if child.poll() is None:
                stop_owned(child)
            raise

    def train(self, epoch, previous):
        env = dict(self.env, CUDA_VISIBLE_DEVICES=','.join(map(str,self.run['train_gpus'])))
        cmd = [self.run['train_python']]
        if len(self.run['train_gpus']) > 1:
            cmd += ['-m','torch.distributed.run','--standalone','--nproc-per-node',str(len(self.run['train_gpus']))]
        cmd += ['-m','simplevla.sft.night_train','--settings',str(self.settings),'--epoch',str(epoch)]
        paused = read_result(self.out/'paused_checkpoint.json')
        if paused.get('requested_epoch') == epoch and Path(paused['checkpoint']).exists():
            previous = paused
        if previous:
            cmd += ['--resume',previous['checkpoint']]
        self.status('training', epoch=epoch, epochs=self.run['epochs'])
        return self.execute(cmd, self.out/f'train-epoch-{epoch:03d}.log', env, training=True)

    def evaluate(self, checkpoint, folder, manifest=None):
        manifest = Path(manifest or self.run['validation'])
        count = len(read_cells(manifest))
        existing = read_result(folder/'summary.json')
        if existing.get('valid') == existing.get('planned') == count:
            return existing
        ev = self.run['evaluation']
        logs = self.out/f'services-{time.time_ns()}'
        model = self.run['name']
        cmd = [ev['python'],'-u','-m','simplevla.eval.serve','--strategy','harness',
               '--qwen-checkpoint',checkpoint,'--model',model,'--vllm-python',ev['vllm_python'],
               '--qwen-gpus',','.join(map(str,ev['planner_gpus'])),
               '--sam-checkpoint',ev['sam_checkpoint'],'--sam-gpu',str(ev['sam_gpu']),
               '--openpi-root',ev['openpi_root'],'--pi-checkpoint',ev['pi_checkpoint'],
               '--pi-gpus',str(ev['pi_gpu']),'--gpu-memory-utilization','0.75',
               '--max-num-seqs','16','--max-model-len','8192','--start-timeout','1200',
               '--flashinfer-py311-overlay','--vllm-port',str(ev['vllm_port']),
               '--sam-port',str(ev['sam_port']),'--openpi-port',str(ev['pi_port']),'--logs',str(logs)]
        with (self.out/'services.log').open('a') as stream:
            service = subprocess.Popen(cmd,cwd=ROOT,env=self.env,stdout=stream,
                                       stderr=subprocess.STDOUT,start_new_session=True)
        write_json(self.out/'active_service.json',dict(pid=service.pid,command=cmd,logs=str(logs)))
        ep = SimpleNamespace(strategy='harness',planner='chat',model=model,
             planner_url=f"http://127.0.0.1:{ev['vllm_port']}/v1",sam_url=f"http://127.0.0.1:{ev['sam_port']}",
             vla_backend='openpi',openpi_host='127.0.0.1',openpi_port=ev['pi_port'],openpi_ports='')
        try:
            deadline = time.monotonic()+1250
            while True:
                if self.stopped():
                    return None
                if service.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError(f'evaluation services failed: {logs}')
                try:
                    check_endpoints(ep,timeout=3)
                    break
                except (OSError,ValueError,TimeoutError):
                    time.sleep(3)
            cmd = [ev['python'],'-u','-m','simplevla.eval.evaluate','--dataset','libero',
                   '--manifest',str(manifest),'--policy','harness','--model',model,
                   '--planner-url',ep.planner_url,'--sam-url',ep.sam_url,
                   '--openpi-port',str(ev['pi_port']),'--parallel','16',
                   '--render-gpus',','.join(map(str,ev['render_gpus'])),
                   '--harness-version','4','--behavior-profile','h1','--max-turns',str(ev.get('max_turns',20)),
                   '--max-steps','400','--long-max-steps','600','--episode-seconds','600',
                   '--out',str(folder)]
            if not self.execute(cmd, self.out/f'{folder.name}.log'):
                return None
        finally:
            if service.poll() is None:
                stop_owned(service)
        report = read_result(folder/'summary.json')
        if report.get('valid') != count or report.get('planned') != count:
            raise RuntimeError(f'incomplete evaluation: {folder}')
        return report

    def main(self):
        with (self.out/'.pipeline.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            actual = hashlib.sha256(Path(self.run['data']).read_bytes()).hexdigest()
            if actual != self.run['data_sha256']:
                raise ValueError('frozen dataset hash changed')
            results, previous = [], None
            for epoch in range(1,self.run['epochs']+1):
                if self.stopped():
                    self.status('paused', next_epoch=epoch)
                    return
                marker = self.out/f'epoch-{epoch:03d}.json'
                archived = self.out/f'epoch-{epoch:03d}.archived.json'
                state = read_result(marker) or read_result(archived)
                if not state:
                    if not self.train(epoch,previous):
                        self.status('paused',next_epoch=epoch)
                        return
                    state = read_result(marker)
                if state.get('requested_epoch') != epoch:
                    raise RuntimeError('missing epoch completion marker')
                previous = state
                result = dict(state)
                if self.run.get('evaluation'):
                    self.status('evaluating',epoch=epoch,checkpoint=state['checkpoint'])
                    report = self.evaluate(state['checkpoint'],self.out/f'libero-epoch-{epoch:03d}')
                    if report is None:
                        self.status('paused',next_epoch=epoch)
                        return
                    result.update(successes=report['successes'],success_rate=report['success_rate'],
                                  eval_wall_s=report.get('invocation',{}).get('wall_s'))
                results.append(result)
                write_json(self.out/'epochs.json',results)
                if self.run.get('evaluation'):
                    write_json(self.out/'best_checkpoint.json',max(results,key=lambda x:x['success_rate']))
                prune(self.run)
            self.status('main_completed',epochs=self.run['epochs'],checkpoint=previous['checkpoint'])
            jobs=[]
            for config in self.run.get('followups',[]):
                if self.stopped():
                    break
                path=Path(config)
                follow=json.loads(path.read_text())
                if follow.get('initialize_from_parent'):
                    follow['base_model']=previous['checkpoint']
                    write_json(path,follow)
                dest=Path(follow['out']);dest.mkdir(parents=True,exist_ok=True)
                with (dest/'pipeline.log').open('a') as log:
                    child=subprocess.Popen([sys.executable,'-u','-m','simplevla.sft.night_pipeline',
                                             '--settings',str(path)],cwd=ROOT,env=self.env,stdout=log,
                                             stderr=subprocess.STDOUT,start_new_session=True)
                jobs.append(dict(pid=child.pid,settings=str(path),out=str(dest)))
            self.status('followups_running' if jobs else 'completed',followups=jobs,
                        checkpoint=previous['checkpoint'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings',required=True,type=Path)
    p.add_argument('--eval-checkpoint',type=Path)
    p.add_argument('--eval-manifest',type=Path)
    a=p.parse_args(); pipeline=Pipeline(a.settings)
    try:
        if a.eval_checkpoint:
            pipeline.status('evaluation_preflight')
            report=pipeline.evaluate(str(a.eval_checkpoint),pipeline.out/'preflight-eval',a.eval_manifest)
            pipeline.status('evaluation_preflight_passed' if report else 'paused',summary=report)
        else:
            pipeline.main()
    except BaseException as exc:
        pipeline.status('failed',error=repr(exc))
        raise


if __name__=='__main__':
    main()
