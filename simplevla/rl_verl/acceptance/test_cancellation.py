"""Request timeouts must stop the remote generation, not only its local await."""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch
from omegaconf import OmegaConf
from verl.workers.rollout.llm_server import LLMServerClient


def test_native_client_cancellation_releases_remote_and_load_balancer():
    async def check():
        started=asyncio.Event();wire=[];aborted=[];released=[];cancelled=[]
        class Generate:
            def remote(self,**kwargs):
                wire.append(kwargs['request_id']);started.set()
                return asyncio.create_task(asyncio.sleep(300))
        class Abort:
            def remote(self,request_id,reset_prefix_cache):
                aborted.append((request_id,reset_prefix_cache))
                async def done():return {'aborted':True}
                return asyncio.create_task(done())
        server=SimpleNamespace(generate=Generate(),abort_request=Abort())
        client=LLMServerClient(OmegaConf.create({'actor_rollout_ref':{'rollout':{'name':'vllm'}}}),None)
        async def acquire(request_id):return 'only-server',server
        client._acquire_server=acquire;client._release_server=released.append
        def cancel(ref,force):cancelled.append(force);ref.cancel()
        with patch('ray.cancel',cancel):
            task=asyncio.create_task(client.generate('episode:turn',prompt_ids=[1],sampling_params={}))
            await started.wait();task.cancel()
            try:await task
            except asyncio.CancelledError:pass
            else:raise AssertionError('Cancellation was swallowed')
        assert len(wire)==1 and aborted==[(wire[0],False)]
        assert cancelled==[False] and released==['only-server']
    asyncio.run(check())
