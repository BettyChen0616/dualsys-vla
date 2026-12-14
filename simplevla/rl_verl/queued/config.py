import json
from pathlib import Path
from omegaconf import OmegaConf
from ..configuration import STORAGE, WORK, validate
from ..contracts import write_json

PARENT = 'qwen35-fa2-32x8-six-step-20261207'
PREVIOUS = 'qwen35-fa2-32x8-step6-to30-20261207'


def build(run_id):
    if not run_id or '/' in run_id or run_id in ('.', '..'):
        raise ValueError('Invalid run identity')
    c = OmegaConf.create(json.loads((STORAGE/'runs'/PARENT/'resolved_config.json').read_text()))
    c.trainer.total_training_steps = 100
    c.trainer.total_epochs = 4
    c.trainer.save_freq = 10  # Hook exports temporary evaluation weights; only step 100 saves state.
    c.trainer.resume_mode = 'disable'
    c.trainer.resume_from_path = None
    c.trainer.experiment_name = run_id
    c.trainer.default_local_dir = str(WORK/'ckpt/rl-verl'/run_id)
    c.simplevla.run_id = run_id
    c.simplevla.run_dir = str(STORAGE/'runs'/run_id)
    c.simplevla.parent_run = PARENT
    c.simplevla.min_free_gib = 10
    c.simplevla.project_budget_bytes = 300_000_000_000
    c.simplevla.checkpoint_estimated_bytes = 51 * 2**30
    c.simplevla.inference_estimated_bytes = 9 * 2**30
    c.simplevla.evaluation_steps = list(range(10, 101, 10))
    c.simplevla.evaluation_ports = [19500, 19514, 19521]
    c.simplevla.ephemeral_evaluation = True
    c.simplevla.evaluation_record_video = False
    c.simplevla.checkpoint_policy = 'final_only'
    c.simplevla.probe_fixture = str(STORAGE/'data/rl-acceptance/h1-sync-probe-v1/batch.jsonl')
    validate(c)
    return c


def prepare(c):
    out = Path(c.simplevla.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = OmegaConf.to_container(c, resolve=True)
    path = out/'resolved_config.json'
    if path.exists() and json.loads(path.read_text()) != data:
        raise RuntimeError('Frozen queued configuration changed')
    write_json(path, data)
    return out


def build_schedule(c):
    from ..continuation.schedule import loader, groups
    from ..continuation.state import preserved_driver_rng
    with preserved_driver_rng():
        batches = loader(c)
        expected = {}
        for epoch in range(c.trainer.total_epochs):
            for batch in batches:
                step = len(expected) + 1
                expected[str(step)] = groups(c, step, batch['extra_info'])
                if step == c.trainer.total_training_steps:
                    break
            if len(expected) == c.trainer.total_training_steps:
                break
    if len(expected) != 100:
        raise RuntimeError('Incomplete 100-step data schedule')
    previous = json.loads((STORAGE/'runs'/PREVIOUS/'acceptance/schedule.json').read_text())
    for step, groups_old in previous['schedule'].items():
        if expected[step] != groups_old:
            raise RuntimeError(f'Previous experiment data/RNG identity differs at step {step}')
    write_json(Path(c.simplevla.run_dir)/'acceptance/schedule.json',
               dict(passed=True, total_steps=100, previous_first_30_matched=True, schedule=expected))
