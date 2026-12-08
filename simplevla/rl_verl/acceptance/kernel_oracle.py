"""Independent FP32 forward/backward references for the installed training kernels."""
import argparse
import inspect
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from flash_attn import flash_attn_func
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from causal_conv1d import causal_conv1d_fn
from simplevla.rl_verl.runtime import kernel_dispatch
from simplevla.rl_verl.contracts import write_json


def compare(name,inputs,fast,reference):
    # Identical quantized inputs; the reference performs its arithmetic in FP32.
    a=[x.detach().clone().requires_grad_(True) for x in inputs]
    b=[x.detach().float().requires_grad_(True) for x in inputs]
    y=fast(*a);r=reference(*b)
    dy=torch.randn_like(r)
    ga=torch.autograd.grad((y.float()*dy).sum(),a)
    gb=torch.autograd.grad((r*dy).sum(),b)
    def err(x,z):
        return {'rel_l2':((x.float()-z).norm()/z.norm().clamp_min(1e-8)).item(),
                'max_abs':(x.float()-z).abs().max().item(),'finite':bool(torch.isfinite(x).all())}
    result={'output':err(y,r),'gradients':[err(x,z) for x,z in zip(ga,gb)]}
    result['passed']=all(v['finite'] and v['rel_l2']<.025 for v in [result['output'],*result['gradients']])
    print(name,result,flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(815)
    torch.backends.cuda.matmul.allow_tf32=False
    result={'dispatch':kernel_dispatch(),'gpu':torch.cuda.get_device_name(0)}
    def rand(*shape):return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
    q,k,v=[rand(2,129,4,64) for _ in range(3)]
    def sdpa(q,k,v):return torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True).transpose(1,2)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        result['flash_attention_2']=compare('fa2',[q,k,v],lambda q,k,v:flash_attn_func(q,k,v,causal=True),sdpa)
    for tokens in (65,129):
        q,k,v=[rand(1,tokens,4,32) for _ in range(3)]
        g=-torch.rand(1,tokens,4,device='cuda');beta=torch.sigmoid(rand(1,tokens,4))
        result[f'gdn_{tokens}']=compare('gdn',[q,k,v,g,beta],
            lambda q,k,v,g,b:chunk_gated_delta_rule(q,k,v,g,b,use_qk_l2norm_in_kernel=True)[0],
            lambda q,k,v,g,b:inspect.unwrap(hf.torch_chunk_gated_delta_rule)(q,k,v,g,b,use_qk_l2norm_in_kernel=True)[0])
    x=rand(2,16,65);w=rand(16,4)
    result['causal_conv1d']=compare('conv',[x,w],lambda x,w:causal_conv1d_fn(x,w,activation='silu'),
        lambda x,w:torch.nn.functional.silu(torch.nn.functional.conv1d(x,w[:,None],padding=3,groups=16)[...,:x.shape[-1]]))
    result['passed']=all(v['passed'] for v in result.values() if isinstance(v,dict) and 'passed' in v)
    write_json(a.out,result)
    assert result['passed']

if __name__=='__main__':main()
