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
    for host, micro, deployment, expected in (
            ({'name':'3090'}, 1, 'roilab201-four-3090', ['1']),
            ({}, 4, None, ['1','4']),
            ({}, 4, 'a800-2b-round2-gpu01234', ['4'])):
        out = tmp_path/(deployment or 'legacy-a800')
        c = NS(simplevla=NS(run_dir=str(out), project_root=str(ROOT), deployment=deployment,
                           checkpoint_policy='async_raw_each_step', run_id='release-test'),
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
        assert '--async-checkpoint' in fsdp
        gradients = [x for x in commands if 'simplevla.rl_verl.acceptance.full_gradient_oracle' in x]
        assert [x[x.index('--micro')+1] for x in gradients] == expected
        assert json.loads((out/'acceptance/stage.json').read_text())['state'] == 'completed'


def test_acceptance_records_failed_subprocess(tmp_path):
    from simplevla.rl_verl.acceptance import host_suite
    c = NS(simplevla=NS(run_dir=str(tmp_path), project_root=str(ROOT),
            deployment='a800-2b-round2-gpu01234', checkpoint_policy='async_raw_each_step', run_id='failure-test'),
        trainer=NS(default_local_dir=str(tmp_path/'ckpt'), total_training_steps=30),
        data=NS(train_batch_size=32),
        actor_rollout_ref=NS(actor=NS(ppo_micro_batch_size_per_gpu=4), rollout=NS(n=8)))
    error = host_suite.subprocess.CalledProcessError(17, ['failed-check'])
    with patch.object(host_suite, 'HOST', {}), patch.object(host_suite.subprocess,'run',side_effect=error):
        with pytest.raises(host_suite.subprocess.CalledProcessError):
            host_suite.run(c)
    status = json.loads((tmp_path/'acceptance/stage.json').read_text())
    assert status['stage'] == 'runtime' and status['state'] == 'failed'
    assert status['returncode'] == 17 and not status['passed']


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


def test_a800_config_preserves_egl_and_trainer_selection(tmp_path):
    import subprocess
    import sys
    data = tmp_path / 'train.jsonl'
    data.touch()
    out = tmp_path / 'local'
    driver = tmp_path / 'driver with spaces'
    vendor = driver / '10_nvidia.json'
    subprocess.run([sys.executable, ROOT/'scripts/deploy/configure.py', '--profile', 'a800',
                    '--store', tmp_path, '--out', out, '--cuda-home', tmp_path/'cuda',
                    '--rl-model', tmp_path/'model', '--sft-data', data,
                    '--egl-library-path', driver, '--egl-vendor-file', vendor], check=True)
    script = '''set -eu
    export SIMPLEVLA_RL_HOST_CONFIG=previous
    export LD_LIBRARY_PATH=/previous
    source "$1"
    test -z "${SIMPLEVLA_RL_HOST_CONFIG:-}"
    test "$SIMPLEVLA_RL_PATHS" = "$2/rl.json"
    test "$LD_LIBRARY_PATH" = "$3:/previous"
    test "$__EGL_VENDOR_LIBRARY_FILENAMES" = "$4"
    '''
    subprocess.run(['bash', '-c', script, 'check', out/'env.sh', out, driver, vendor], check=True)
    assert json.loads((out/'rl.json').read_text())['egl_library_path'] == str(driver)
    assert json.loads((out/'collection.json').read_text())['egl_vendor_file'] == str(vendor)
    sft = json.loads((out/'sft.json').read_text())
    assert sft['train_gpus'] == [0, 1] and sft['optimizer']['accumulation'] == 3
    assert sft['optimizer']['name'] == 'adamw_torch' and sft['epochs'] == 10
    assert sft['train_python'].endswith('/sft-a800/bin/python')


def test_a800_rejects_mismatched_acceptance_before_gpu_use(monkeypatch):
    import sys
    from simplevla.rl_verl.acceptance import host_suite
    from simplevla.rl_verl import host_entry
    monkeypatch.setattr(host_suite, 'HOST', {})
    monkeypatch.setattr(host_entry, 'require_idle', lambda: pytest.fail('unexpected GPU probe'))
    monkeypatch.setattr(sys, 'argv', ['host_suite', '--run-id', 'a800-check', '--micro-batch-size', '1'])
    with pytest.raises(SystemExit) as error:
        host_suite.main()
    assert error.value.code == 2
