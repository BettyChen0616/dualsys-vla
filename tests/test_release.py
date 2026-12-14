"""CPU tests for deployment boundaries, exact gates, and historical dataset compatibility."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_acceptance_preserves_requested_contract(tmp_path):
    from simplevla.rl_verl.acceptance import host_suite
    for host, micro in (({'name':'3090'}, 1), ({}, 4)):
        out = tmp_path/str(micro)
        c = NS(simplevla=NS(run_dir=str(out), project_root=str(ROOT), run_id='release-test'),
               trainer=NS(default_local_dir=str(out/'ckpt'), total_training_steps=30),
               data=NS(train_batch_size=32),
               actor_rollout_ref=NS(actor=NS(ppo_micro_batch_size_per_gpu=micro), rollout=NS(n=8)))
        with patch.object(host_suite, 'HOST', host), patch.object(host_suite.subprocess, 'run') as calls, \
             patch.object(host_suite.shutil, 'copyfile'):
            host_suite.run(c)
        commands = [call.args[0] for call in calls.call_args_list]
        hybrid = next(x for x in commands if 'simplevla.rl_verl.acceptance.hybrid' in x)
        seal = next(x for x in commands if 'simplevla.rl_verl.acceptance.seal' in x)
        fsdp = next(x for x in commands if 'simplevla.rl_verl.acceptance.fsdp' in x)
        for cmd in (hybrid, seal):
            assert cmd[cmd.index('--batch-size')+1] == '32'
            assert cmd[cmd.index('--rollout-n')+1] == '8'
        assert seal[seal.index('--micro')+1] == str(micro)
        assert ('--async-checkpoint' in fsdp) == bool(host)
        gradients = [x for x in commands if 'simplevla.rl_verl.acceptance.full_gradient_oracle' in x]
        assert [x[x.index('--micro')+1] for x in gradients] == (['1'] if host else ['1','4'])


def test_legacy_task_exception_never_allows_eval_state(tmp_path):
    from simplevla.sft import data
    cells = [NS(benchmark='libero', suite='libero_spatial', task_id=0, init_id=i,
                init_sha256=f'{i:064x}') for i in range(160)]
    image = tmp_path/'frame.jpg'
    image.write_bytes(b'only existence is needed by the loader')
    row = dict(source=dict(cell='libero/libero_90/t000_i030_s0', init_sha256='f'*64),
               tool='stop', arguments={}, context={}, decision='done', images=[dict(label='front', path=str(image))])
    path = tmp_path/'train.jsonl'
    path.write_text(json.dumps(row)+'\n')
    with patch.object(data, 'read_cells', return_value=cells):
        with pytest.raises(ValueError, match='validation/test'):
            data.load_training_rows(path, tmp_path/'eval.tsv')
        assert len(data.load_training_rows(path, tmp_path/'eval.tsv', allow_legacy_task_holdout=True)) == 1
        row['source']['init_sha256'] = cells[0].init_sha256
        path.write_text(json.dumps(row)+'\n')
        with pytest.raises(ValueError, match='validation/test'):
            data.load_training_rows(path, tmp_path/'eval.tsv', allow_legacy_task_holdout=True)


def test_dependency_paths_remain_inside_project():
    repos = json.loads((ROOT/'deployment/repositories.json').read_text())
    for repo in repos:
        assert (ROOT/repo['path']).resolve().is_relative_to(ROOT)
        assert len(repo['commit']) == 40
    assert {x['path'] for x in repos} >= {'rpent', 'openpi', 'code/x-as-policies', 'code/LIBERO', 'code/LIBERO-PRO'}


def test_configure_preserves_virtualenv_interpreter(tmp_path):
    import subprocess
    import sys
    executable = tmp_path/'venv/bin/python'
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    data = tmp_path/'train.jsonl'
    data.write_text('{}\n')
    subprocess.run([sys.executable, str(ROOT/'scripts/deploy/configure.py'), '--profile', '3090',
                    '--store', str(tmp_path/'store'), '--out', str(tmp_path/'config'),
                    '--cuda-home', '/usr/local/cuda-12.9', '--train-python', str(executable),
                    '--rl-model', str(tmp_path/'model'), '--sft-data', str(data)], check=True)
    settings = json.loads((tmp_path/'config/rl.json').read_text())
    assert settings['python'] == str(executable)
    assert settings['python'] != str(executable.resolve())
