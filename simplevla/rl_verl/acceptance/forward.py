"""Full retained Qwen3.5: HF oracle vs actual verl monkey-patched ordinary forward."""
import argparse
import gc
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText
from verl.utils.tokenizer import hf_processor,build_multimodal_processor_inputs
from verl.models.transformers.monkey_patch import apply_monkey_patch
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.contracts import write_json
from .fixtures import load,reference_fp32_head


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    c=build('parity');path=c.actor_rollout_ref.model.path
    processor=hf_processor(path);rows=load(processor)
    model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,attn_implementation=c.actor_rollout_ref.model.override_config.attn_implementation).cuda().eval()
    model.config.use_cache=False;model.config.text_config.use_cache=False
    def forward(row,patched):
        imgs=[Image.open(x['path']).convert('RGB') for x in row['images']]
        features=build_multimodal_processor_inputs(processor,text=[row['raw_prompt']],images=imgs,mm_processor_kwargs={})
        features['input_ids']=torch.tensor([row['prompt_ids']+row['response_ids']])
        features['attention_mask']=torch.ones_like(features['input_ids'])
        features.pop('mm_token_type_ids',None)
        features={k:v.cuda() for k,v in features.items()}
        positions=torch.tensor(row['position_ids'],device='cuda')[:,None,:]
        with torch.no_grad():
            output=model(**features,position_ids=positions,use_cache=False)
            start=len(row['prompt_ids'])-1;n=len(row['response_ids'])
            logits=output.logits[:,start:start+n,:].float()/.6
            lp=logits.log_softmax(-1).gather(-1,torch.tensor(row['response_ids'],device='cuda')[None,:,None]).squeeze().cpu()
        for img in imgs:img.close()
        return lp
    original_head=reference_fp32_head(model)
    reference=[forward(r,False) for r in rows]
    model.lm_head.forward=original_head
    apply_monkey_patch(model,use_remove_padding=False,ulysses_sp_size=1,use_fused_kernels=False)
    actual=[forward(r,True) for r in rows]
    delta=torch.cat([(a-b).flatten() for a,b in zip(actual,reference)]).abs()
    result={'rows':len(rows),'images':[len(r['images']) for r in rows],
            'token_lengths':[len(r['prompt_ids'])+len(r['response_ids']) for r in rows],
            'mean_abs':delta.mean().item(),'p99_abs':delta.quantile(.99).item(),'max_abs':delta.max().item(),
            'max_memory_gib':torch.cuda.max_memory_allocated()/2**30}
    result['passed']=result['mean_abs']<=.01 and result['p99_abs']<=.05
    write_json(a.out,result);print(result,flush=True)
    assert result['passed']


if __name__=='__main__':main()
