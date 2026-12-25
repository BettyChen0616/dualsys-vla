"""SAM and RLDX sessions owned by one rollout, stopped before every update."""
import os
from pathlib import Path
import subprocess
import time
import urllib.request
from simplevla.robocasa.configuration import environment
from simplevla.rl_verl.services import ToolServices
from simplevla.rl_verl.contracts import write_json
from simplevla.eval.serve import health


class RoboCasaServices(ToolServices):
    def start(self):
        c = self.config
        self.directory.mkdir(parents=True,exist_ok=False)
        env = environment(dict(c.robocasa_host))
        specs = [
            ('sam', [c.sam_python,'-u','-m','simplevla.harness.sam_server','--checkpoint',c.sam_checkpoint,
                     '--port',str(c.sam_port)], c.sam_gpu),
            ('rldx',[c.env_python,'-u','-m','simplevla.robocasa.rl.rldx_server','--model-path',c.pi_checkpoint,
                     '--host','127.0.0.1','--port',str(c.pi_port)],c.pi_gpu)]
        try:
            for name,cmd,gpu in specs:
                if gpu not in c.gpus:
                    raise ValueError('Tool GPU outside authorized range')
                with (self.directory/f'{name}.log').open('x') as stream:
                    p = subprocess.Popen([cmd[0],'-m','simplevla.rl_verl.child',*cmd],cwd=c.project_root,
                        env={**env,'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=stream,
                        stderr=subprocess.STDOUT,start_new_session=True)
                self.processes.append(p)
            write_json(self.directory/'processes.json',dict(pids=[p.pid for p in self.processes],
                       rldx_gpu=c.pi_gpu,sam_gpu=c.sam_gpu,render_gpus=list(c.render_gpus)))
            expires=time.monotonic()+900
            while True:
                if any(p.poll() is not None for p in self.processes):
                    raise RuntimeError(f'RoboCasa tool service exited: {self.directory}')
                try:
                    health(c.sam_url+'/call',2)
                    health(c.vla_url+'/call',2)
                    return
                except (OSError,ValueError,TimeoutError,RuntimeError):
                    if time.monotonic()>expires:
                        raise RuntimeError('RoboCasa tools failed readiness')
                    time.sleep(1)
        except BaseException:
            self.close()
            raise
