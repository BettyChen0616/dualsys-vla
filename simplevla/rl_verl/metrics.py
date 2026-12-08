"""One SwanLab point per committed outer step, persistent run identity and replay."""
import json
from pathlib import Path
import uuid
from .contracts import write_json


class CommittedLogger:
    def __init__(self,project_name,experiment_name,default_backend,config):
        self.root=Path(config['simplevla']['run_dir'])
        self.ckpt=Path(config['trainer']['default_local_dir'])
        self.total_steps=int(config['trainer']['total_training_steps'])
        self.root.mkdir(parents=True,exist_ok=True)
        identity=self.root/'swanlab_identity.json'
        if identity.exists():self.identity=json.loads(identity.read_text())
        else:
            self.identity={'id':uuid.uuid4().hex,'published_step':0}
            write_json(identity,self.identity)
        self.enabled='swanlab' in default_backend
        if self.enabled:
            import swanlab
            swanlab.init(project=project_name,name=experiment_name,id=self.identity['id'],resume='allow',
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
        if step in (1,3,self.total_steps) and self.latest()>=step:
            write_json(self.root/'training_status.json',dict(committed_step=step,
                status='complete' if step==self.total_steps else ('first_three_steps_healthy' if step==3 else 'first_step_committed'),
                reward=data.get('rollout/reward_mean'),entropy=data.get('actor/entropy'),
                swanlab_run_id=self.identity['id']))

    def latest(self):
        p=self.ckpt/'latest_checkpointed_iteration.txt'
        return int(p.read_text()) if p.exists() else 0

    def replay(self):
        committed=self.latest()
        for p in sorted((self.root/'metrics').glob('step-*.json')):
            row=json.loads(p.read_text());step=row['step']
            if self.identity['published_step']<step<=committed:
                if self.enabled:
                    import swanlab
                    swanlab.log(row['data'],step=step)
                self.identity['published_step']=step
                write_json(self.root/'swanlab_identity.json',self.identity)
