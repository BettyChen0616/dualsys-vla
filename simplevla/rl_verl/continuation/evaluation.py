"""Evaluate the committed final HF export on frozen LIBERO-160 and Pro-800."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from simplevla.eval.contract import ROOT,read_cells,read_result,write_json
from simplevla.eval.summarize import summarize,write_episode_index
from simplevla.eval.serve import stop_owned
from simplevla.rl.services import serving

HERE=None
PLAN=None
CELLS=None


def prepare(run_id, step, smoke=False):
    global HERE, PLAN, CELLS
    if not run_id or "/" in run_id or run_id in (".",".."): raise ValueError("Invalid run identity")
    from ..deployment import HOST, PATHS
    if HOST or PATHS:
        from ..host_evaluation import prepare as prepare_host
        HERE, PLAN, CELLS = prepare_host(run_id, step, smoke)
        return
    work=ROOT.parent.parent;store=ROOT.parent/'dualsys-storage'
    training=store/"runs"/run_id
    c=json.loads((training/"resolved_config.json").read_text())
    ephemeral=c['simplevla'].get('ephemeral_evaluation',False)
    smoke_step=0 if ephemeral else 6
    if step not in c['simplevla'].get('evaluation_steps',[10,20,30]) and not (smoke and step==smoke_step):
        raise ValueError('Unexpected evaluation boundary')
    HERE=training/('acceptance/eval-smoke' if smoke else f'evaluations/step-{step:06d}')
    HERE.mkdir(parents=True,exist_ok=True)
    source=Path(c['simplevla']['resume_from_checkpoint']) if smoke and not ephemeral else Path(c['trainer']['default_local_dir'])/f'global_step_{step}'
    manifests=[('libero160','libero',store/'data/sft_554/libero160.tsv',160,
                '512af63b1ac5e14acaac1b60dba222c3bc77d17828967eb6c3b2a93f802b2030'),
               ('pro800','libero-pro',store/'data/captain-pro-800/manifest.tsv',800,
                '22b986ac33ca64f7ece100ef2c9f73bbd53023fd9e2723d164eacbf45294150f')]
    datasets=[]
    for name,benchmark,path,count,sha in manifests:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha, 'Frozen evaluation manifest changed'
        if smoke:
            lines=path.read_text().splitlines()
            path=HERE/f'{name}.tsv';path.write_text('\n'.join(lines[:2])+'\n');count=1
        datasets.append(dict(name=name,dataset=benchmark,manifest=str(path),expected=count,record_video=name=='pro800' and c['simplevla'].get('evaluation_record_video',True)))
    datasets[1]['initial_state_bank']=str(store/'data/captain-pro-800')
    PLAN=dict(run_dir=str(HERE),checkpoint=str(source/'actor/huggingface'),source_checkpoint=str(source),update_index=step,
        model=f'qwen35-4b-fa2-step{step}',eval_python=str(store/'envs/rpent/bin/python'),
        vllm_python=str(store/'envs/rl-verl-qwen35/bin/python'),openpi_root=str(ROOT/'openpi'),
        pi_checkpoint=c['simplevla']['pi_checkpoint'],sam_checkpoint=c['simplevla']['sam_checkpoint'],
        plan_gpu='0',sam_gpu='1',pi_gpu='1',render_gpus='2,3',parallel=16,gpus=[0,1,2,3],
        vllm_port=19500,sam_port=19514,pi_port=19521,datasets=datasets,smoke=smoke,
        manifest_sha256={d['name']:hashlib.sha256(Path(d['manifest']).read_bytes()).hexdigest() for d in datasets},
        initial_state_bank_sha256=hashlib.sha256((store/'data/captain-pro-800/contract.json').read_bytes()).hexdigest())
    if ephemeral:
        PLAN['temporary_inference_only']=step!=c['trainer']['total_training_steps']
    path=HERE/'plan.json'
    if path.exists() and json.loads(path.read_text())!=PLAN:raise RuntimeError('Evaluation plan changed')
    write_json(path,PLAN)
    CELLS={d['name']:read_cells(Path(d['manifest'])) for d in PLAN['datasets']}

def update(stage,**details):
    status={'stage':stage,'pid':os.getpid(),'time_beijing':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'checkpoint':PLAN['checkpoint'],'checkpoint_update':PLAN['update_index'],'parallel':PLAN['parallel'],
            'gpus':PLAN['gpus'],'planned':sum(d['expected'] for d in PLAN['datasets']),**details}
    write_json(HERE/'status.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)

def commands(dataset):
    cmd=[PLAN['eval_python'],'-u','-m','simplevla.eval.evaluate','--dataset',dataset['dataset'],
         '--manifest',dataset['manifest'],'--policy','harness','--model',PLAN['model'],
         '--planner-url',f"http://127.0.0.1:{PLAN['vllm_port']}/v1",'--sam-url',f"http://127.0.0.1:{PLAN['sam_port']}",
         '--openpi-port',str(PLAN['pi_port']),'--parallel',str(PLAN['parallel']),'--render-gpus',PLAN['render_gpus'],
         '--retry-infra','1','--harness-version','4','--behavior-profile','h1','--max-turns','20',
         '--max-steps','400','--long-max-steps','600','--episode-seconds','600','--out',str(HERE/dataset['name'])]
    if dataset.get('initial_state_bank'):cmd+=['--initial-state-bank',dataset['initial_state_bank']]
    if dataset.get('record_video'):cmd+=['--record-video']
    return cmd

def reports():
    return {d['name']:summarize(CELLS[d['name']],HERE/d['name']) for d in PLAN['datasets']}

def progress(stage,**details):
    current=reports()
    compact={name:{k:r[k] for k in ('planned','valid','successes','success_rate','infra_errors','missing','host_final_successes','ever_success')} for name,r in current.items()}
    update(stage,valid=sum(r['valid'] for r in current.values()),datasets=compact,**details)
    write_json(HERE/'comparison.json',current)
    for name,r in current.items():
        (HERE/name).mkdir(exist_ok=True)
        write_json(HERE/name/'progress_summary.json',r)
    return current

def preflight():
    from simplevla.eval.captain_pro import load_start
    step=PLAN['update_index']
    checkpoint=Path(PLAN['checkpoint']);source=Path(PLAN['source_checkpoint'])
    commit=json.loads((source/'commit.json').read_text())
    assert commit['outer_step']==step
    if PLAN.get('temporary_inference_only'):
        assert commit['kind']=='temporary_inference_only'
        assert not list((source/'actor').glob('*.pt')), 'Temporary export contains recovery shards'
    else:
        checkpoint_root=Path(PLAN.get('checkpoint_root',str(source.parent)))
        pointer=json.loads((checkpoint_root/'inference_model.json').read_text())
        assert pointer['step']==step
        assert Path(pointer['path']).resolve()==checkpoint.resolve()
        latest=int((checkpoint_root/'latest_checkpointed_iteration.txt').read_text())
        assert latest>=step if PLAN.get('retained_inference_only') else latest==step
    config=json.loads((checkpoint/'config.json').read_text())
    assert config['model_type']=='qwen3_5' and config.get('head_dtype')=='float32'
    for name in ('config.json','tokenizer_config.json'):
        assert (checkpoint/name).is_file(),name
    if not (checkpoint/'preprocessor_config.json').is_file():
        processor = json.loads((checkpoint/'processor_config.json').read_text())
        if not processor.get('image_processor'):
            raise ValueError('Missing checkpoint image processor')
    saved={x['path']:x['bytes'] for x in commit['files']}
    files=[]
    for p in sorted(checkpoint.glob('*.safetensors')):
        relative=str(p.relative_to(source));assert saved[relative]==p.stat().st_size
        with p.open('rb') as stream:
            length=int.from_bytes(stream.read(8),'little');header=json.loads(stream.read(length))
        assert all(v['dtype']=='BF16' for k,v in header.items() if k!='__metadata__')
        h=hashlib.sha256()
        with p.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8<<20),b''):h.update(chunk)
        files.append(dict(path=p.name,bytes=p.stat().st_size,sha256=h.hexdigest()))
    assert files,'Missing automatic HF export'
    export=dict(source_outer_step=step,source_optimizer_steps=commit['optimizer_steps'],files=files,
        export=('live FSDP state gathered for evaluation' if PLAN.get('temporary_inference_only') else
                'live FSDP state gathered during resumable boundary checkpoint'),dtype='bfloat16')
    write_json(HERE/'export_validation.json',export)
    for d in PLAN['datasets']:
        assert len(CELLS[d['name']])==d['expected']
        assert hashlib.sha256(Path(d['manifest']).read_bytes()).hexdigest()==PLAN['manifest_sha256'][d['name']]
        subprocess.run(commands(d)+['--dry-run'],cwd=ROOT,check=True)
    if 'pro800' in CELLS:
        bank=next(d['initial_state_bank'] for d in PLAN['datasets'] if d['name']=='pro800')
        assert hashlib.sha256((Path(bank)/'contract.json').read_bytes()).hexdigest()==PLAN['initial_state_bank_sha256']
        for cell in CELLS['pro800']:load_start(bank,cell)
    assert all(c.init_id in (40,41,42,43) and c.seed==0 for c in CELLS['libero160'])
    write_json(HERE/'preflight.json',{'checked_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
               'libero_cells':len(CELLS['libero160']),'pro_cells':len(CELLS.get('pro800',[])),'pro_frozen_states_validated':len(CELLS.get('pro800',[])),
               'weight_files':export['files'],'commands':{d['name']:commands(d) for d in PLAN['datasets']},'status':'passed'})


def main(check=False):
    if check:preflight();return
    with (HERE/'.queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        complete=False
        try:
            preflight()
            for attempt in range(1,4):
                current=progress('checking_completion',service_attempt=attempt)
                if all(current[d['name']]['valid']==d['expected'] for d in PLAN['datasets']):
                    complete=True;break
                progress('starting_services',service_attempt=attempt)
                service_dir=HERE/f'services-{time.time_ns()}'
                try:
                    with serving(PLAN,service_dir) as services:
                        progress('services_ready',service_attempt=attempt,service_pid=services.pid)
                        for d in PLAN['datasets']:
                            if summarize(CELLS[d['name']],HERE/d['name'])['valid']==d['expected']:continue
                            worker=None;cmd=commands(d)
                            logfile=HERE/f"{d['name']}-attempt{attempt}-{time.time_ns()}.log"
                            write_json(HERE/f"{d['name']}-command.json",cmd)
                            with logfile.open('x') as log:
                                worker=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                            try:
                                while worker.poll() is None:
                                    progress('evaluating',active_dataset=d['name'],worker_pid=worker.pid,
                                             service_pid=services.pid,service_attempt=attempt)
                                    if services.poll() is not None:raise RuntimeError('evaluation service exited')
                                    time.sleep(15)
                                if worker.returncode:raise RuntimeError(f'{d["name"]} incomplete: exit {worker.returncode}; {logfile}')
                                report=summarize(CELLS[d['name']],HERE/d['name'])
                                if report['valid']!=d['expected']:raise RuntimeError(f'{d["name"]} has missing/invalid episodes')
                                write_episode_index(HERE/d['name'],CELLS[d['name']])
                                progress('dataset_complete',active_dataset=d['name'])
                            finally:
                                if worker is not None and worker.poll() is None:stop_owned(worker)
                    complete=True;break
                except (OSError,RuntimeError) as exc:
                    progress('retrying_infrastructure',service_attempt=attempt,error=str(exc))
            if not complete:raise RuntimeError('evaluation remains incomplete after 3 service attempts; verified HF export retained')
            current=progress('finalizing')
            assert all(current[d['name']]['valid']==d['expected'] for d in PLAN['datasets'])
            progress('completed',hf_checkpoint_retained=True)
        except BaseException as exc:
            progress('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc),hf_checkpoint_retained=True)
            raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);parser.add_argument('--step',type=int,required=True);parser.add_argument('--smoke',action='store_true');parser.add_argument('--check',action='store_true');parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args();prepare(args.run_id,args.step,args.smoke)
    if args.prepare_only:print(HERE/'plan.json');raise SystemExit(0)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    main(args.check)
