"""Seal inspected evidence only for the exact tested runtime and configuration."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.contracts import digest,write_json
from simplevla.rl_verl.preflight import source_fingerprint,numerical_contract,inventory
from simplevla.rl_verl.deployment import HOST


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--micro',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--rollout-n',type=int,default=4)
    p.add_argument('--total-steps',type=int,default=1);p.add_argument('overrides',nargs='*');a=p.parse_args()
    c=build(a.run_id,micro=a.micro,total_steps=a.total_steps,batch_size=a.batch_size,rollout_n=a.rollout_n,overrides=a.overrides)
    out=Path(c.simplevla.run_dir);root=out/'acceptance'
    evidence=[]
    def read(name):
        p=root/name;r=json.loads(p.read_text());evidence.append(dict(path=name,sha256=digest(p)));return r
    tests=ET.parse(root/'contracts.xml').getroot()
    suites=list(tests) if tests.tag=='testsuites' else [tests]
    assert sum(int(x.get('tests',0)) for x in suites)>=44
    assert all(int(x.get('failures',0))==0 and int(x.get('errors',0))==0 for x in suites)
    evidence.append(dict(path='contracts.xml',sha256=digest(root/'contracts.xml')))
    for name in ('transport.json','fp32_oracle.json','hybrid_probability.json','hybrid_sync.json','tools_smoke.json','online-smoke/result.json','online-smoke/native_update.json'):
        r=read(name);assert r['passed'],name
        if name=='hybrid_probability.json':
            assert (r['groups'],r['n'],r['rows'])==(a.batch_size,a.rollout_n,a.batch_size*a.rollout_n)
    for name in ('qwen35_forward.json','kernels.json','hybrid_update.json','inference_export.json'):
        r=read(name);assert r['passed'],name
        if name=='hybrid_update.json':assert (r['groups'],r['n'],r['micro'])==(a.batch_size,a.rollout_n,a.micro)
    for rank in range(4):
        r=read(f'matched_fsdp/fsdp-rank{rank}.json')
        assert r['finite_fp32_updates']
        if c.simplevla.get('checkpoint_policy', '').startswith('async_raw'):
            assert r.get('async_native_checkpoint') and r.get('phase_and_checkpoint_exact')
    for rank in range(4):
        for micro in ((a.micro,) if HOST else (1,4)):
            r=read(f'hf_oracle_micro{micro}/full-gradient-oracle-rank{rank}.json');assert r['passed']
        r=read(f'recovery-rank{rank}.json');assert r['passed']
    inv=inventory(c)
    write_json(root/'gates.json',dict(environment=inv['environment'],hardware=inv['hardware'],versions=inv['versions'],model_config_sha256=inv['model_config_sha256'],source_fingerprint=source_fingerprint(),numerical_contract=numerical_contract(c),
        evidence=evidence,G1='passed',G2='passed',G3='passed',G4='passed',
        G5='pending_first_complete_online_round',G6='component_restore_passed_online_resume_pending',
        micro4='passed' if not HOST or a.micro==4 else 'not_tested',
        tested_micros=[a.micro] if HOST else [1,4],gradient_reference='independent HF at each tested micro shape',
        cross_micro_bf16_parity='diagnostic; not an invariant of BF16 batch shape',notes='Exact frozen runtime, selected micro and batch contract; evidence is mandatory.'))
    write_json(out/'kernel_manifest.json',inv)
    print(root/'gates.json')

if __name__=='__main__':main()
