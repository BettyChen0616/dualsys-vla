"""Actual RoboCasa pass@4 observations with the unchanged 20-turn H1 prompt."""
import json
from pathlib import Path
import torch
from PIL import Image
from verl.utils.tokenizer import build_multimodal_processor_inputs, normalize_token_ids
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from simplevla.harness_v4.protocol import context_text
from simplevla.rl_verl.contracts import digest


def load(processor, source):
    original=[json.loads(line) for line in Path(source).read_text().splitlines()]
    rows=[]
    for row in original:
        images=[Image.open(x['path']).convert('RGB') for x in row['images']]
        parts=[{'type':'text','text':context_text(row['context'])}]
        for item in row['images']:
            parts += [{'type':'text','text':item['label']},{'type':'image'}]
        messages=[{'role':'system','content':row['system']},{'role':'user','content':parts}]
        kw=dict(tools=row['tools'],tokenize=False,enable_thinking=False)
        raw=processor.apply_chat_template(messages,add_generation_prompt=True,**kw)
        answer={'role':'assistant','content':row['decision'],'tool_calls':[{'type':'function',
            'function':{'name':row['tool'],'arguments':row['arguments']}}]}
        full_text=processor.apply_chat_template([*messages,answer],add_generation_prompt=False,**kw)
        mm=build_multimodal_processor_inputs(processor,text=[raw],images=images,mm_processor_kwargs={})
        prompt=normalize_token_ids(mm)
        full_mm=build_multimodal_processor_inputs(processor,text=[full_text],images=images,mm_processor_kwargs={})
        full_ids=normalize_token_ids(full_mm)
        assert full_ids[:len(prompt)]==prompt,'RoboCasa assistant boundary drift'
        response=full_ids[len(prompt):]
        assert 0<len(response)<=768 and len(prompt)<=7424
        full=torch.tensor([full_ids])
        dummy=type('PositionContext',(),{'processor':processor})()
        pos=AgentLoopWorker._compute_position_ids(dummy,full,torch.ones_like(full),dict(mm))[0].tolist()
        rows.append(dict(turn_id=0,prompt_ids=prompt,response_ids=response,
            response_logprobs=[-1.]*len(response),response_mask=[1]*len(response),
            raw_prompt=raw,images=[{**e,'sha256':digest(e['path'])} for e in row['images']],
            image_grid_thw=mm['image_grid_thw'].tolist(),mm_processor_kwargs={},position_ids=pos,
            context=row['context'],messages=messages,tools=row['tools'],legacy_message=answer))
        for image in images: image.close()
    assert len(rows)==6 and sorted(len(r['images']) for r in rows)==[2,2,4,4,6,6]
    return rows
