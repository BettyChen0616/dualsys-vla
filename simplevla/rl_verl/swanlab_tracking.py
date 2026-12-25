"""Keep release experiments in the original SwanLab account and project."""
import csv
import io
import json
from pathlib import Path

ACCOUNT = 'janechen525'
PROJECT = 'simplevla-rl-verl'
API_HOST = 'https://api.swanlab.cn'
WEB_HOST = 'https://swanlab.cn'
PROJECT_URL = f'{WEB_HOST}/@{ACCOUNT}/{PROJECT}'
LOGIN_COMMAND = 'python -m swanlab login --relogin --host https://api.swanlab.cn'


def require_account(project=PROJECT):
    """Authenticate and read the existing project without creating an experiment."""
    if project != PROJECT:
        raise RuntimeError(f'Expected SwanLab project {ACCOUNT}/{PROJECT}')
    import swanlab
    try:
        api = swanlab.Api(host=API_HOST)
        username = api.username
    except Exception:
        raise RuntimeError(f'SwanLab authentication failed. Log in as {ACCOUNT} with {LOGIN_COMMAND}') from None
    if username != ACCOUNT:
        raise RuntimeError(f'SwanLab account is {username!r}. Expected {ACCOUNT}. Use {LOGIN_COMMAND}')
    try:
        response = api.project(f'{ACCOUNT}/{PROJECT}').wrapper()
        accessible = response.ok and response.data.name == PROJECT
    except Exception:
        accessible = False
    if not accessible:
        raise RuntimeError(f'Cannot access the existing SwanLab project {ACCOUNT}/{PROJECT}')
    return dict(account=ACCOUNT, workspace=ACCOUNT, project=PROJECT, url=PROJECT_URL, passed=True)


def completed_evaluations(root, config):
    """Expose only fully completed frozen evaluations as comparable scalar columns."""
    result = {}
    total = int(config['trainer']['total_training_steps'])
    settings = config['simplevla']
    for path in sorted((Path(root)/'evaluations').glob('step-*/status.json')):
        status = json.loads(path.read_text())
        if status.get('stage') != 'completed':
            continue
        step = int(path.parent.name.split('-')[-1])
        if not 0 < step <= total or status.get('checkpoint_update') != step:
            raise ValueError(f'Wrong evaluation step in {path}')
        names = settings.get('final_evaluation_datasets', settings.get('evaluation_datasets', ['libero160'])) if step == total else settings.get('evaluation_datasets', ['libero160'])
        data = status['datasets']
        if set(data) != set(names):
            raise ValueError(f'Unexpected evaluation datasets in {path}')
        metrics = {'eval/step': step}
        expected_total = 0
        for name in names:
            expected = {'libero160':160, 'pro800':800, 'robocasa340':340}[name]
            row = data[name]
            count = row['successes']
            if (row['planned'] != expected or row['valid'] != expected
                    or not isinstance(count, int) or not 0 <= count <= expected
                    or abs(row['success_rate'] - count/expected) > 1e-10):
                raise ValueError(f'Incomplete or inconsistent evaluation in {path}')
            metrics.update({f'eval/{name}/successes':count, f'eval/{name}/success_rate':count/expected,
                            f'eval/{name}/valid':expected})
            expected_total += expected
        if status['valid'] != expected_total:
            raise ValueError(f'Incomplete evaluation in {path}')
        result[step] = metrics
    return result


def write_results(root, identity, evaluations):
    """One local table per experiment. Cloud experiments share the project table."""
    root = Path(root)
    training = {int(p.stem.split('-')[-1]):json.loads(p.read_text())['data']
                for p in (root/'metrics').glob('step-*.json')}
    columns = ['run_id','swanlab_id','step','reward','entropy',
               'libero160_successes','libero160_success_rate','pro800_successes','pro800_success_rate',
               'robocasa340_successes','robocasa340_success_rate']
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for step in sorted(training.keys() | evaluations.keys()):
        data, ev = training.get(step, {}), evaluations.get(step, {})
        row = dict(run_id=root.name, swanlab_id=identity['id'], step=step,
                   reward=data.get('rollout/reward_mean'), entropy=data.get('actor/entropy'))
        for name in ('libero160','pro800','robocasa340'):
            for key in ('successes','success_rate'):
                row[f'{name}_{key}'] = ev.get(f'eval/{name}/{key}')
        writer.writerow(row)
    pending = root/'.results.csv.tmp'
    pending.write_text(stream.getvalue())
    pending.replace(root/'results.csv')


if __name__ == '__main__':
    print(json.dumps(require_account(), ensure_ascii=False, indent=2))
