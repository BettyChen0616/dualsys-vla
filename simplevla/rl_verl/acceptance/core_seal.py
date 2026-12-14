"""Seal completed model-specific checks; explicitly reuse established A800 infrastructure."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from ..configuration import build
from ..contracts import digest, write_json
from ..preflight import inventory, numerical_contract


def main(run_id, evidence_run=None):
    c = build(run_id)
    assert c.simplevla.get('deployment') == 'a800-2b-round2-gpu0123'
    assert (c.data.train_batch_size,c.actor_rollout_ref.rollout.n,
            c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu) == (32,8,4)
    out = Path(c.simplevla.run_dir)
    root = out/'acceptance'
    source = out.parent/evidence_run/'acceptance' if evidence_run else root
    if evidence_run:
        assert '/' not in evidence_run and evidence_run not in ('.','..')
        previous_core = json.loads((source/'gates.json').read_text())
        current = numerical_contract(c)
        # A new run name changes tracing metadata, not rollout numerics.
        current['rollout']['trace']['experiment_name'] = previous_core['numerical_contract']['rollout']['trace']['experiment_name']
        for key in ('model','actor','rollout','algorithm','dp','envs','comparison_reference_run','egl_library_path'):
            assert previous_core['numerical_contract'][key] == current[key], key
    evidence = []
    def read(name):
        p = source/name
        value = json.loads(p.read_text())
        evidence.append(dict(path=str(p) if evidence_run else name,sha256=digest(p)))
        return value
    tests = ET.parse(source/'contracts.xml').getroot()
    suites = list(tests) if tests.tag == 'testsuites' else [tests]
    assert sum(int(s.get('tests',0)) for s in suites) >= 44
    assert all(int(s.get('failures',0)) == int(s.get('errors',0)) == 0 for s in suites)
    evidence.append(dict(path=str(source/'contracts.xml') if evidence_run else 'contracts.xml',sha256=digest(source/'contracts.xml')))
    for name in ('transport.json','fp32_oracle.json','qwen35_forward.json','kernels.json',
                 'hybrid_probability.json','hybrid_sync.json','hybrid_update.json',
                 'matched_fsdp/inference_export.json'):
        r = read(name)
        assert r['passed'], name
        if name.startswith('hybrid_'):
            assert (r['groups'],r['n']) == (32,8), name
        if name == 'hybrid_update.json': assert r['micro'] == 4
    diagnostics = []
    for rank in range(4):
        r = read(f'matched_fsdp/fsdp-rank{rank}.json')
        assert r['finite_fp32_updates'] and r['phase_and_checkpoint_exact'] and r['async_native_checkpoint']
        assert read(f'hf_oracle_micro4/full-gradient-oracle-rank{rank}.json')['passed']
        name = f'hf_oracle_micro1/full-gradient-oracle-rank{rank}.json'
        if (source/name).exists(): diagnostics.append(dict(path=name,passed=read(name)['passed']))
    inv = inventory(c)
    previous = Path(c.simplevla.run_dir).parent/'a800-release-1214/acceptance'
    previous_gates = json.loads((previous/'gates.json').read_text())
    assert all(previous_gates[k] == 'passed' for k in ('G1','G2','G3','G4'))
    assert previous_gates['environment'] == inv['environment']
    for name in ('gates.json','tools_smoke.json','recovery-rank0.json'):
        p = previous/name
        evidence.append(dict(path=str(p),sha256=digest(p)))
    if not evidence_run and (root/'tools_smoke.json').exists():
        assert read('tools_smoke.json')['passed']
    write_json(root/'gates.json',dict(
        validation_mode='current_core_established_a800_infra',
        numerical_evidence_run=evidence_run or run_id,
        environment=inv['environment'],hardware=inv['hardware'],versions=inv['versions'],
        model_config_sha256=inv['model_config_sha256'],source_fingerprint=inv['source_fingerprint'],
        numerical_contract=numerical_contract(c),evidence=evidence,tested_micros=[4],
        G1='passed',G2='passed',G3='tp4_passed_tools_reused',G4='native_component_restore_passed',
        G5='pending_first_complete_online_round',G6='component_restore_passed_online_resume_pending',
        nonproduction_micro1=diagnostics,
        reused_infrastructure='Existing A800 tool services, H1 simulator and sampler/resume workflow; user requested direct RL after completed core checks',
        not_repeated=['standalone simulator smoke','second native recovery roundtrip','standalone evaluation smoke'],
        runtime_checks_retained=['PI/SAM readiness each rollout','finite updates','FP32 master/gradient checks','updated-policy probability probes','durable checkpoint publication']))
    write_json(root/'stage.json',dict(stage='core_complete_infra_reused',passed=True,state='completed',
        full_suite_completed=False,production_micro=4))
    write_json(out/'kernel_manifest.json',inv)
    print(root/'gates.json')


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True)
    p.add_argument('--evidence-run',help='Reuse identical DP4/TP4 numerical evidence when only tool placement changes')
    a=p.parse_args();main(a.run_id,a.evidence_run)
