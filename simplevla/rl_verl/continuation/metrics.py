"""Publish completed updates while separately recording the durable recovery step."""
import json
from ..metrics import CommittedLogger
from ..contracts import write_json


class ContinuationLogger(CommittedLogger):
    def latest(self):
        return super().latest() or 6

    def replay(self):
        # Non-checkpoint steps are valid completed updates, but are not durable.
        for path in sorted((self.root/'metrics').glob('step-*.json')):
            row=json.loads(path.read_text()); step=row['step']
            if self.identity['published_step'] < step:
                if self.enabled:
                    import swanlab
                    swanlab.log(row['data'], step=step)
                self.identity['published_step']=step
                write_json(self.root/'swanlab_identity.json', self.identity)

    def log(self, data, step):
        path=self.root/f'metrics/step-{step:06d}.json'
        data={**data, 'training/recoverable_step': self.latest()}
        evaluation=self.root/f'evaluations/step-{step:06d}/training_state_preserved.json'
        checkpoint=self.root/f'checkpoints/step-{step:06d}.json'
        if evaluation.exists():
            elapsed=json.loads(evaluation.read_text())['elapsed_seconds']
            data['timing_s/boundary_evaluation']=elapsed
            if 'timing_s/step' in data: data['timing_s/step_excluding_evaluation']=max(0.,data['timing_s/step']-elapsed)
        if checkpoint.exists():
            data['timing_s/recovery_point_save']=json.loads(checkpoint.read_text())['save_seconds']
        row=dict(step=step, data=data)
        if path.exists() and json.loads(path.read_text()) != row:
            raise RuntimeError('Existing completed metrics must be archived before a recovery retry')
        write_json(path, row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        self.replay()
        write_json(self.root/'training_status.json', dict(completed_step=step, recoverable_step=self.latest(),
            status='complete' if step==self.total_steps else 'training',
            reward=data.get('rollout/reward_mean'), entropy=data.get('actor/entropy'), swanlab_run_id=self.identity['id']))
