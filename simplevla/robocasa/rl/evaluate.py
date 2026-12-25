"""Run frozen RoboCasa-340 at a durable inference checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from simplevla.rl_verl.contracts import write_json
from simplevla.robocasa.configuration import ROOT, environment


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-id',required=True)
    p.add_argument('--step',type=int,required=True)
    args=p.parse_args()
    paths=json.loads(Path(os.environ['SIMPLEVLA_RL_PATHS']).read_text())
    run=Path(paths['storage'])/'runs'/args.run_id
    config=json.loads((run/'resolved_config.json').read_text())
    s=config['simplevla']
    label=f'step-{args.step:06d}'
    out=run/'evaluations'/label
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=Path(config['trainer']['default_local_dir'])/f'global_step_{args.step}'/'actor/huggingface'
    ev=dict(s['evaluation_settings'])
    host=dict(s['robocasa_host'],planner_model=str(checkpoint),planner_gpus=[0],sam_gpu=1,vla_gpu=1,
        planner_port=s['evaluation_ports'][0],sam_port=s['evaluation_ports'][1],vla_port=s['evaluation_ports'][2],
        served_model_name='qwen35-4b-robocasa',max_num_seqs=32,planner_memory_utilization=.35,report=str(out),
        rldx_server_module='simplevla.robocasa.rl.rldx_server')
    ev.update(host=host,parallel=s['evaluation_parallel'],render_gpus=[2,3],baseline_label=label)
    settings=dict(out=str(run),validation=ev.pop('manifest'),evaluation=ev,stop_files=[str(run/'PAUSE_EVALUATION')])
    write_json(out/'settings.json',settings)
    cmd=[host['python'],'-u','-m','simplevla.robocasa.rl.eval_queue','--settings',str(out/'settings.json'),
         '--checkpoint',str(checkpoint),'--label',label]
    subprocess.run(cmd,cwd=ROOT,env=environment(host),check=True)
    state=json.loads((out/'status.json').read_text())
    if state['stage']!='completed' or state['valid']!=340:
        raise RuntimeError('RoboCasa-340 evaluation incomplete')
    state['splits']=state['datasets']
    state['datasets']={'robocasa340':{k:state[k] for k in ('planned','valid','successes','success_rate')}}
    state['checkpoint_update']=args.step
    write_json(out/'status.json',state)


if __name__=='__main__':main()
