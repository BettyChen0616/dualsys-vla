"""One isolated LIBERO/H1 session; native generation travels over private stdio RPC."""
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
    from .child import bind_to_parent
    bind_to_parent()
    # Preserve a dedicated protocol descriptor before any simulator/native prints.
    rpc = os.fdopen(os.dup(sys.stdout.fileno()),'w',buffering=1)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    # Import the existing LIBERO bootstrap before probing MuJoCo/EGL.
    import robots.libero.env_server  # establishes its required import-order guard
    from rpent.utils.egl import cuda_to_egl_map
    render_gpu=int(os.environ['SIMPLEVLA_RENDER_GPU'])
    egl_mapping=cuda_to_egl_map()
    if render_gpu not in egl_mapping:
        raise RuntimeError(f'No NVIDIA EGL device for physical GPU {render_gpu}: {egl_mapping}')
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(egl_mapping[render_gpu])
    from simplevla.harness_v4.agent import Agent
    from simplevla.harness_v4.runtime import Runtime
    from simplevla.harness_v4.planner import Planner
    from x_harness.core.errors import InfrastructureError
    from .contracts import write_json
    job = json.loads(Path(job_path).read_text())
    c,cfg = job['cell'],job['config']
    out=Path(job['out']);out.mkdir(parents=True,exist_ok=False)
    frames=out/'frames';frames.mkdir()
    args=SimpleNamespace(benchmark=c['benchmark'],suite=c['suite'],task=c['task_id'],
        init_id=c['init_id'],seed=c['seed'],init_sha256=c['init_sha256'],assets_dir=None,
        initial_state_bank=None,max_steps=600 if c['suite'] in {'libero_10','libero_90'} else 400,
        max_turns=20,episode_seconds=600,planner_timeout=120,sam_url=cfg['sam_url'],
        vla_backend='openpi',openpi_host='127.0.0.1',openpi_port=cfg['pi_port'],
        rpent_vla_url='',harness_version=4,behavior_profile='h1',external_limits=False,out=out)
    planner=Planner('qwen4b-h1-native','http://unused',profile='h1')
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
            runtime=Runtime(args,resources,frames)
            runtime.record_audit=lambda value:emit(audit,value)
            agent=Agent(planner,runtime,args,lambda value:emit(trace,value),lambda value:emit(audit,value))
            result=agent.run()
            result['init_state_sha256']=runtime.init_sha256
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
