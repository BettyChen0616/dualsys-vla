"""Native verl token generation while the unchanged H1 agent owns its episode."""
import asyncio
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import signal
import time

import torch
from PIL import Image
from verl.utils.tokenizer import hf_processor, hf_tokenizer, build_multimodal_processor_inputs, normalize_token_ids
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from .contracts import seed_for, digest, write_json, validate_decision


class H1Worker:
    def __init__(self,config,llm_client,slot):
        self.config=config
        self.server_manager=llm_client
        self.slot=slot
        self.processor=hf_processor(config.actor_rollout_ref.model.path, use_fast=True)
        self.tokenizer=hf_tokenizer(config.actor_rollout_ref.model.path)
        if self.processor is None or self.processor.config.model_type!='qwen3_5':
            raise ValueError('Expected Qwen3.5 processor')
        self.active=None

    async def cancel(self):
        p=self.active
        if p and p.returncode is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:await asyncio.wait_for(p.wait(),10)
            except asyncio.TimeoutError:
                os.killpg(p.pid,signal.SIGKILL);await p.wait()

    async def run(self,job):
        cfg=self.config.simplevla
        directory=Path(job['out'])
        directory.parent.mkdir(parents=True,exist_ok=True)
        jobfile=directory.with_suffix('.job.json')
        job_config = {'sam_url':cfg.sam_url,'pi_port':cfg.pi_port}
        if cfg.get('benchmark') == 'robocasa365':
            job_config['vla_url'] = cfg.vla_url
        write_json(jobfile,{**job,'config':job_config})
        env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(str(x) for x in cfg.gpus),
             'SIMPLEVLA_RENDER_GPU':str(cfg.render_gpus[self.slot%len(cfg.render_gpus)]),
             'LD_LIBRARY_PATH':os.pathsep.join(filter(None,(cfg.egl_library_path,os.environ.get('LD_LIBRARY_PATH')))),
             'MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl','OMP_NUM_THREADS':'1',
             'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
             'PYTHONPATH':os.pathsep.join((cfg.project_root,str(Path(cfg.project_root)/'rpent')))}
        if cfg.get('benchmark') == 'robocasa365':
            from simplevla.robocasa.configuration import environment
            env = {**env, **environment(dict(cfg.robocasa_host)),
                   'CUDA_VISIBLE_DEVICES':','.join(str(x) for x in cfg.gpus),
                   'SIMPLEVLA_RENDER_GPU':str(cfg.render_gpus[self.slot%len(cfg.render_gpus)])}
        env.pop('MUJOCO_EGL_DEVICE_ID',None)
        decisions=[]
        with directory.with_suffix('.env.log').open('w') as log:
            p=await asyncio.create_subprocess_exec(cfg.env_python,'-u','-m',cfg.get('env_module','simplevla.rl_verl.env_server'),
                '--job',str(jobfile),cwd=cfg.project_root,env=env,stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,stderr=log,start_new_session=True,limit=32<<20)
            self.active=p
            try:
                while True:
                    line=await asyncio.wait_for(p.stdout.readline(),720)
                    if not line:raise RuntimeError(f'Environment exited without result: {jobfile}')
                    request=json.loads(line)
                    if request['kind']=='error':raise RuntimeError(request['error'])
                    if request['kind']=='result':
                        result=request['result'];break
                    if request['kind']!='generate':raise ValueError('Invalid env RPC')
                    try:
                        completion,d=await asyncio.wait_for(self.generate(request,job,len(decisions)),request['timeout'])
                    except asyncio.TimeoutError:
                        # Let the unchanged H1 agent distinguish its episode deadline from
                        # a backend failure. Never manufacture a zero reward here.
                        try:
                            p.stdin.write((json.dumps({'error':'Native generation RPC timed out'})+'\n').encode())
                            await p.stdin.drain()
                        except (BrokenPipeError,ConnectionResetError):
                            pass
                        continue
                    decisions.append(d)
                    with gzip.open(directory/'generations.jsonl.gz','at') as f:
                        f.write(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n')
                    p.stdin.write((json.dumps({'completion':completion})+'\n').encode())
                    await p.stdin.drain()
                if await asyncio.wait_for(p.wait(),30)!=0:raise RuntimeError('Env cleanup failed')
            finally:
                await self.cancel();self.active=None
        if result['init_state_sha256']!=job['cell']['init_sha256']:
            raise ValueError('Environment initial state hash differs')
        return {**job,'result':result,'reward':float(result['success_at_stop']),'decisions':decisions}

    async def generate(self,request,job,turn):
        body=request['body']
        messages=deepcopy(body['messages'])
        images=[]
        for m in messages:
            if isinstance(m['content'],list):
                for part in m['content']:
                    if part['type']=='image_url':
                        part.clear();part.update(type='image')
        image_records=[{**entry,'sha256':digest(entry['path'])} for entry in request['images']]
        images=[Image.open(e['path']).convert('RGB') for e in image_records]
        # Same H1 messages/tool schema/template flags; only transport changes.
        raw=self.processor.apply_chat_template(messages,tools=body['tools'],
            add_generation_prompt=True,tokenize=False,enable_thinking=False)
        mm=build_multimodal_processor_inputs(self.processor,text=[raw],images=images,mm_processor_kwargs={})
        prompt=normalize_token_ids(mm)
        if len(prompt)>7424:raise ValueError(f'H1 prompt overflow: {len(prompt)}; no truncation')
        params=dict(temperature=.6,top_p=1.,top_k=-1,max_tokens=768,logprobs=True,
                    seed=seed_for(42,job['policy_version'],job['group_uid'],job['trial_index'],turn))
        started=time.monotonic()
        output=await self.server_manager.generate(request_id=f"{job['trajectory_uid']}:{turn}",
            prompt_ids=prompt,sampling_params=params,image_data=images,mm_processor_kwargs={})
        if output.stop_reason == 'aborted':
            raise RuntimeError('Native vLLM generation was aborted')
        response=list(output.token_ids)
        full=torch.tensor([prompt+response],dtype=torch.long)
        positions=AgentLoopWorker._compute_position_ids(self,full,torch.ones_like(full),dict(mm))[0].tolist()
        from vllm.tool_parsers import ToolParserManager
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        chat_request=ChatCompletionRequest(**body)
        parser=ToolParserManager.get_tool_parser('qwen3_coder')(self.tokenizer,tools=chat_request.tools)
        text=self.tokenizer.decode(response,skip_special_tokens=True)
        parsed=parser.extract_tool_calls(text,chat_request)
        completion={'choices':[{'message':{'role':'assistant','content':parsed.content,
                           'tool_calls':[c.model_dump() for c in parsed.tool_calls]},
                           'finish_reason':output.extra_fields.get('finish_reason')}],
                    'usage':{'prompt_tokens':len(prompt),'completion_tokens':len(response)}}
        decision=dict(turn_id=turn,prompt_ids=prompt,response_ids=response,response_mask=[1]*len(response),
            response_logprobs=list(output.log_probs or []),position_ids=positions,
            images=image_records,image_grid_thw=mm['image_grid_thw'].tolist(),mm_processor_kwargs={},
            raw_prompt=raw,messages=messages,tools=body['tools'],raw_response=text,
            completion=completion,context=request['context'],generation_s=time.monotonic()-started,
            sampling=params,policy_version=job['policy_version'])
        validate_decision(decision)
        for img in images:img.close()
        return completion,decision
