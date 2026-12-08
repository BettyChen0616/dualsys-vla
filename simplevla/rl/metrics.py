"""Rank-zero local metrics and SwanLab logging, without model/data uploads."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from simplevla.eval.contract import write_json


def has_credentials():
    from swanlab.sdk.internal.settings import create_settings
    return bool(create_settings().api_key)


class Metrics:
    def __init__(self, config, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.stream = (self.output / 'metrics.jsonl').open('a')
        self.run = None
        tracking = config.get('swanlab', {})
        if not tracking.get('enabled', False):
            return
        curve_path = self.output.parent / 'swanlab_curve.json'
        if curve_path.is_file():
            # The persistent reporter owns the experiment's RL-step cloud curve.
            # Keep all micro-step details in metrics.jsonl below.
            write_json(self.output / 'metrics_destination.json',
                       dict(cloud='rl_update_curve', registration=str(curve_path)))
            return
        import swanlab
        mode = tracking.get('mode', 'auto')
        if mode == 'auto':
            mode = 'online' if has_credentials() else 'offline'
        public_config = {k: config[k] for k in ('training', 'policy_version', 'update_index',
                                               'train_gpus', 'checkpoint') if k in config}
        run_id = hashlib.sha256(tracking.get('id', str(self.output.resolve())).encode()).hexdigest()[:20]
        self.run = swanlab.init(project=tracking.get('project', 'simplevla-rl'), public=False,
            workspace=tracking.get('workspace'), group=tracking.get('group'),
            name=tracking.get('name', f"grpo-update-{config['update_index']:06d}"),
            id=run_id, resume='allow' if mode == 'online' else None,
            mode=mode, log_dir=str(self.output / 'swanlog'), config=public_config,
            settings=swanlab.Settings(interactive=False, probe={'git': False, 'runtime': False}))
        write_json(self.output / 'swanlab_run.json', dict(mode=self.run.mode, run_id=self.run.id,
            project=tracking.get('project', 'simplevla-rl'), workspace=tracking.get('workspace'),
            url=self.run.url if self.run.mode == 'online' else None, directory=str(self.run.dir)))

    def log(self, values):
        row = {'time_beijing': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **values}
        self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        self.stream.flush()
        if self.run:
            self.run.log(values, step=values.get('micro_step'))

    def finish(self, summary):
        if self.run:
            self.run.config.update({'result': summary})
            self.run.finish()
        self.stream.close()
