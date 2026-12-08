"""Owned PI/SAM processes with explicit GPU mapping, health barriers and teardown."""
import os
from pathlib import Path
import subprocess
import time
from simplevla.eval.serve import stop_owned, health, check_openpi
from .contracts import write_json


class ToolServices:
    def __init__(self,config,directory):
        self.config=config;self.directory=Path(directory);self.processes=[]

    def start(self):
        c=self.config
        self.directory.mkdir(parents=True,exist_ok=False)
        specs=[('sam',[c.env_python,'-u','-m','simplevla.harness.sam_server','--checkpoint',c.sam_checkpoint,
                      '--port',str(c.sam_port)],c.project_root,c.sam_gpu),
               ('pi',[str(Path(c.openpi_root)/'.venv/bin/python'),'-u','-m','simplevla.eval.openpi_server',
                      '--checkpoint',c.pi_checkpoint,'--port',str(c.pi_port)],c.openpi_root,c.pi_gpu)]
        env={**os.environ,'PYTHONPATH':os.pathsep.join((c.project_root,str(Path(c.project_root)/'rpent'))),
             'XLA_PYTHON_CLIENT_PREALLOCATE':'false','OMP_NUM_THREADS':'1',
             'NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'}
        try:
            for name,cmd,cwd,gpu in specs:
                if gpu not in c.gpus:raise ValueError('Tool GPU outside authorized GPU range')
                with (self.directory/f'{name}.log').open('x') as f:
                    owned_cmd=[cmd[0],'-m','simplevla.rl_verl.child',*cmd]
                    p=subprocess.Popen(owned_cmd,cwd=cwd,env={**env,'CUDA_VISIBLE_DEVICES':str(gpu)},
                        stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                self.processes.append(p)
            write_json(self.directory/'processes.json',{'pids':[p.pid for p in self.processes],
                       'pi_gpu':c.pi_gpu,'sam_gpu':c.sam_gpu,'render_gpus':list(c.render_gpus)})
            expires=time.monotonic()+900
            while True:
                if any(p.poll() is not None for p in self.processes):raise RuntimeError('Tool service exited')
                try:
                    health(c.sam_url+'/call',2);check_openpi('127.0.0.1',c.pi_port,2);return
                except (OSError,ValueError,TimeoutError):
                    if time.monotonic()>expires:raise RuntimeError('Tools failed readiness')
                    time.sleep(1)
        except BaseException:
            self.close();raise

    def close(self):
        for p in reversed(self.processes):stop_owned(p)
        self.processes.clear()
