"""One isolated RoboCasa/H1 session; native generation travels over private stdio RPC."""
import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import select
import sys
from types import SimpleNamespace


def run(job_path):
    from simplevla.rl_verl.child import bind_to_parent
    bind_to_parent()
    # Preserve a dedicated protocol descriptor before any simulator/native prints.
    rpc = os.fdopen(os.dup(sys.stdout.fileno()),'w',buffering=1)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    from simplevla.robocasa.configuration import activate
    activate()
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ.pop("RLDX_RESET_SEED", None)
    from rpent.utils.egl import cuda_to_egl_map
    render_gpu=int(os.environ['SIMPLEVLA_RENDER_GPU'])
    egl_mapping=cuda_to_egl_map()
    if render_gpu not in egl_mapping:
        raise RuntimeError(f'No NVIDIA EGL device for physical GPU {render_gpu}: {egl_mapping}')
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(egl_mapping[render_gpu])
    from simplevla.harness_v4.agent import Agent
    from simplevla.robocasa.runtime import Runtime
    from simplevla.robocasa.planner import RoboCasaPlanner
    from simplevla.robocasa.prompts import system_prompt, task_prompt, RoboCasaMemory
    from x_harness.core.errors import InfrastructureError
    from simplevla.rl_verl.contracts import write_json
    job = json.loads(Path(job_path).read_text())
    c,cfg = job['cell'],job['config']
    out=Path(job['out']);out.mkdir(parents=True,exist_ok=False)
    frames=out/'frames';frames.mkdir()
    args=SimpleNamespace(benchmark='robocasa365',task_name=c['task_name'],split=c['split'],
        seed=c['seed'],expected_initial_state_sha256=c['init_sha256'],max_steps=20000,
        max_turns=20,episode_seconds=1800 if c['split']=='atomic' else 3600,
        planner_timeout=120,sam_url=cfg['sam_url'],vla_url=cfg['vla_url'],
        behavior_profile='h1',external_limits=False,out=out)
    system=system_prompt(args.task_name,args.max_turns,args.episode_seconds)
    planner=RoboCasaPlanner('qwen4b-robocasa-native','http://unused',profile='h1',system=system)
    write_json(out/'config.json',{**job,'limits':dict(max_turns=args.max_turns,max_steps=args.max_steps,
                                                   episode_seconds=args.episode_seconds)})
    (out/'system.txt').write_text(system)
    (out/'task_prompt.txt').write_text(task_prompt(args.task_name))
    original_generate=planner.generate
    current={}
    def generate(context,images,timeout):
        current.update(context=context,images=[{'label':label,'path':str(p.resolve())} for label,p in images])
        return original_generate(context,images,timeout)
    planner.generate=generate
    def post(url,headers,body,timeout):
        rpc.write(json.dumps({'kind':'generate','body':body,'timeout':timeout,**current})+'\n')
        if not select.select([sys.stdin],[],[],timeout)[0]:
            raise InfrastructureError('Native generation RPC timed out')
        line=sys.stdin.readline()
        if not line:
            raise InfrastructureError('Native generation channel closed')
        reply=json.loads(line)
        if 'error' in reply:
            raise InfrastructureError(reply['error'])
        return 200,json.dumps(reply['completion'])
    planner.client._post=post
    try:
        with ExitStack() as resources:
            trace=resources.enter_context(gzip.open(out/'trajectory.jsonl.gz','wt'))
            audit=resources.enter_context(gzip.open(out/'audit.jsonl.gz','wt'))
            def emit(stream,value):
                stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            states=resources.enter_context(gzip.open(out/'control_states.jsonl.gz','wt'))
            runtime=Runtime(args,resources,frames,lambda v:emit(states,v),lambda v:emit(audit,v))
            agent=Agent(planner,runtime,args,lambda value:emit(trace,value),lambda value:emit(audit,value))
            agent.memory=RoboCasaMemory("h1")
            result=agent.run()
            result.update(init_state_sha256=runtime.init_sha256, initial_state_sha256=runtime.init_sha256,
                          task_name=args.task_name,split=args.split,seed=args.seed,benchmark='robocasa365',
                          task_language=runtime.task)
        # Result is sent only AFTER all env/EGL/session cleanup.
        write_json(out/'result.json',result)
        rpc.write(json.dumps({'kind':'result','result':result})+'\n')
    except BaseException as exc:
        write_json(out/'result.json',{'valid':False,'error':repr(exc)})
        rpc.write(json.dumps({'kind':'error','error':repr(exc)})+'\n')
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True)
    run(p.parse_args().job)
