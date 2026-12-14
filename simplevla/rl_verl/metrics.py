"""Log completed steps immediately; distinguish durable checkpoints on recovery."""
import json
from pathlib import Path
import uuid
from .contracts import write_json


class CommittedLogger:
    def __init__(self,project_name,experiment_name,default_backend,config):
        self.root=Path(config['simplevla']['run_dir'])
        self.ckpt=Path(config['trainer']['default_local_dir'])
        self.config=config
        self.total_steps=int(config['trainer']['total_training_steps'])
        self.root.mkdir(parents=True,exist_ok=True)
        identity=self.root/'swanlab_identity.json'
        # A crash can leave completed-step metrics ahead of an async checkpoint.
        # Preserve them as abandoned evidence and use a distinct cloud attempt.
        abandoned=[p for p in (self.root/'metrics').glob('step-*.json')
                   if int(p.stem.split('-')[-1])>self.latest()]
        if abandoned:
            archive=self.root/'metrics-abandoned'/uuid.uuid4().hex
            archive.mkdir(parents=True)
            for path in abandoned:path.rename(archive/path.name)
            if identity.exists():identity.rename(archive/identity.name)
        if identity.exists():self.identity=json.loads(identity.read_text())
        else:
            self.identity={'id':uuid.uuid4().hex,'published_step':0}
            write_json(identity,self.identity)
        self.enabled='swanlab' in default_backend
        if self.enabled:
            import swanlab
            from .swanlab_tracking import ACCOUNT, API_HOST, WEB_HOST, require_account
            require_account(project_name)
            swanlab.init(workspace=ACCOUNT, project=project_name,name=experiment_name,id=self.identity['id'],resume='allow',
                         settings=swanlab.Settings(api_host=API_HOST, web_host=WEB_HOST),
                         config=config,log_dir=str(self.root/'swanlog'),mode='online',on_online_error='raise')
        # A crash after checkpoint commit but before final logging must retain reward/entropy.
        step=self.latest()
        committed_metrics=self.ckpt/f'global_step_{step}/metrics.json'
        local=self.root/f'metrics/step-{step:06d}.json'
        if step and committed_metrics.exists() and not local.exists():
            write_json(local,json.loads(committed_metrics.read_text()))
        self.replay()

    def log(self,data,step):
        # Files are authoritative and keyed by outer step. Overwrites only before commit.
        path=self.root/f'metrics/step-{step:06d}.json'
        row={'step':step,'data':data}
        if path.exists() and json.loads(path.read_text())!=row:
            committed=self.latest()
            if step<=committed:raise RuntimeError('Attempt to change committed metrics')
        write_json(path,row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        self.replay()
        if step in (1,3,self.total_steps):
            write_json(self.root/'training_status.json',dict(completed_step=step,committed_step=self.latest(),
                status='complete' if step==self.total_steps else ('first_three_steps_healthy' if step==3 else 'first_step_completed'),
                reward=data.get('rollout/reward_mean'),entropy=data.get('actor/entropy'),
                swanlab_run_id=self.identity['id']))

    def latest(self):
        p=self.ckpt/'latest_checkpointed_iteration.txt'
        return int(p.read_text()) if p.exists() else 0

    def replay(self):
        from .swanlab_tracking import completed_evaluations, write_results
        evaluations=completed_evaluations(self.root,self.config)
        for p in sorted((self.root/'metrics').glob('step-*.json')):
            row=json.loads(p.read_text());step=row['step']
            if self.identity['published_step']<step:
                if self.enabled:
                    import swanlab
                    swanlab.log(row['data'],step=step)
                self.identity['published_step']=step
                write_json(self.root/'swanlab_identity.json',self.identity)
        # Evaluation metrics have their own upload cursor. Recovering an
        # already-logged training step must still publish a newly completed eval.
        published=self.identity.setdefault('published_evaluations', {})
        for step,data in sorted(evaluations.items()):
            previous=published.get(str(step))
            if previous is not None:
                if previous!=data:
                    raise RuntimeError('Published evaluation changed')
                continue
            if self.enabled:
                import swanlab
                swanlab.log(data,step=step)
                published[str(step)]=data
                write_json(self.root/'swanlab_identity.json',self.identity)
        write_results(self.root,self.identity,evaluations)
