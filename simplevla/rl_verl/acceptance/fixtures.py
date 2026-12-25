"""Frozen historical H1 observations, used only for numerical/transport acceptance."""
import json
from pathlib import Path
from PIL import Image
from verl.utils.tokenizer import build_multimodal_processor_inputs,normalize_token_ids
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from simplevla.harness_v4.protocol import context_text,system_prompt,tool_schemas
from simplevla.rl_verl.contracts import digest
from simplevla.rl_verl.deployment import HOST, LOCATIONS
import torch

SOURCE=Path(LOCATIONS['fixture_source']) if LOCATIONS else Path('/data/gaosy0/ju/code/dualsys-storage/runs/grpo30-gpu23-20261205-183400/update-000001/batch.jsonl')

SFT_FIXTURES = bool(HOST or LOCATIONS.get('fixture_format') == 'sft')

def load(processor):
    if LOCATIONS.get('benchmark') == 'robocasa365':
        from simplevla.robocasa.rl.fixtures import load as load_robocasa
        return load_robocasa(processor, SOURCE)
    original=[json.loads(line) for line in SOURCE.read_text().splitlines()]
    rows=[]
    for count in (2,4,6):
        candidates=[r for r in original if len(r['images'])==count]
        for longest in (False,True):
            row=sorted(candidates,key=lambda r:len(r['prompt_ids'])+len(r['response_ids']) if not SFT_FIXTURES
                       else len(json.dumps(r['context']))+len(r['decision']))[-1 if longest else 0]
            images=[Image.open(item['path']).convert('RGB') for item in row['images']]
            parts=[{'type':'text','text':context_text(row['context'])}]
            for item in row['images']:parts.extend([{'type':'text','text':item['label']},{'type':'image'}])
            messages=[{'role':'system','content':system_prompt('h1')},{'role':'user','content':parts}]
            raw=processor.apply_chat_template(messages,tools=tool_schemas(1),tokenize=False,
                                              add_generation_prompt=True,enable_thinking=False)
            mm=build_multimodal_processor_inputs(processor,text=[raw],images=images,mm_processor_kwargs={})
            prompt=normalize_token_ids(mm)
            if SFT_FIXTURES:
                from simplevla.sft.data import render_pair
                sft_prompt,full_text=render_pair(processor,row)
                assert sft_prompt==raw,'SFT versus H1 prompt drift'
                full_mm=build_multimodal_processor_inputs(processor,text=[full_text],images=images,mm_processor_kwargs={})
                full_ids=normalize_token_ids(full_mm)
                assert full_ids[:len(prompt)]==prompt,'Assistant boundary drift'
                response=full_ids[len(prompt):]
                assert 0<len(response)<=768 and len(prompt)<=7424
                # Replay-only fixtures: these placeholders NEVER enter online GRPO.
                # Forward/gradient acceptance recomputes independent model probabilities.
                row={**row,'prompt_ids':prompt,'response_ids':response,
                     'response_mask':[1]*len(response),'response_logprobs':[-1.]*len(response),
                     'message':{'role':'assistant','content':row['decision'],'tool_calls':[
                         {'type':'function','function':{'name':row['tool'],
                          'arguments':json.dumps(row['arguments'],ensure_ascii=False)}}]}}
            else:
                assert prompt==row['prompt_ids'],'Frozen legacy H1 prompt drift'
            full=torch.tensor([prompt+row['response_ids']])
            dummy=type('PositionContext',(),{'processor':processor})()
            pos=AgentLoopWorker._compute_position_ids(dummy,full,torch.ones_like(full),dict(mm))[0].tolist()
            rows.append(dict(turn_id=0,prompt_ids=prompt,response_ids=row['response_ids'],
                response_logprobs=row['response_logprobs'],response_mask=row['response_mask'],
                raw_prompt=raw,images=[{**e,'sha256':digest(e['path'])} for e in row['images']],
                image_grid_thw=mm['image_grid_thw'].tolist(),mm_processor_kwargs={},position_ids=pos,
                context=row['context'],messages=messages,tools=tool_schemas(1),legacy_message=row['message']))
            for img in images:img.close()
    return rows


def reference_fp32_head(model):
    """Independent HF reference: standard FP32 dense projection, autograd intact."""
    from types import MethodType
    import torch
    original=model.lm_head.forward
    def project(head,hidden):
        with torch.autocast(hidden.device.type,enabled=False):
            return torch.nn.functional.linear(hidden.to(torch.float32),head.weight.to(torch.float32),
                None if head.bias is None else head.bias.to(torch.float32))
    model.lm_head.forward=MethodType(project,model.lm_head)
    model.config.head_dtype='float32'
    return original
