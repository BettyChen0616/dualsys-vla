"""Replay actual H1 request construction through the new native-token transport."""
import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from simplevla.harness_v4.planner import Planner
from simplevla.rl_verl.agent_loop import H1Worker
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.contracts import write_json
from .fixtures import load


async def main(out):
    c=build('transport-acceptance')
    class Replay:
        async def generate(self,**kw):
            assert kw['prompt_ids']==self.row['prompt_ids']
            assert len(kw['image_data'])==len(self.row['images'])
            return SimpleNamespace(token_ids=self.row['response_ids'],log_probs=self.row['response_logprobs'],
                stop_reason='completed',extra_fields={'finish_reason':'stop'})
    replay=Replay();worker=H1Worker(c,replay,0);rows=load(worker.processor)
    results=[]
    def canonical(message):
        return {'content':message.get('content') or '', 'tool_calls':[
            {'name':x['function']['name'],'arguments':json.loads(x['function']['arguments'])}
            for x in message.get('tool_calls',[])]}
    for row in rows:
        replay.row=row
        planner=Planner('replay','http://unused',profile='h1')
        captured={}
        def post(url,headers,body,timeout):
            captured.update(body=body,timeout=timeout,context=row['context'],images=row['images'])
            return 200,json.dumps({'choices':[{'message':row['legacy_message']}],
                                  'usage':{'prompt_tokens':len(row['prompt_ids']),'completion_tokens':len(row['response_ids'])}})
        planner.client._post=post
        original=planner.generate(row['context'],[(x['label'],Path(x['path'])) for x in row['images']],120)
        completion,decision=await worker.generate(captured,
            dict(policy_version=0,group_uid='fixture',trial_index=0,trajectory_uid='fixture'),0)
        assert decision['prompt_ids']==row['prompt_ids']
        assert decision['position_ids']==row['position_ids']
        actual=completion['choices'][0]['message']
        assert canonical(actual)==canonical(row['legacy_message']),(actual,row['legacy_message'])
        parsed=planner.client.parse(completion)
        assert json.loads(parsed['text'])==json.loads(original.text)
        results.append({'images':len(row['images']),'prompt_tokens':len(row['prompt_ids']),
                        'response_tokens':len(row['response_ids']),'passed':True})
    write_json(out,dict(passed=True,rows=results))
    print(json.dumps(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    asyncio.run(main(p.parse_args().out))
