"""Independent algorithm/layout/record tests; no simulator or network required."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from omegaconf import OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import RandomSampler
from simplevla.rl_verl.contracts import p13_dispatch_order,p13_minibatches,seed_for,validate_trajectories
from simplevla.rl_verl.batch import flatten
from simplevla.rl_verl.configuration import build,validate
from recipe.vln_navida.vln_traj_grpo import compute_grpo_trajectory_advantage
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla


def fixtures(n=8,groups=2):
    traj=[]
    for g in range(groups):
        for t in range(n):
            decisions=[]
            for turn in range(1+t%3):
                p=[10,11,12][:1+turn];r=[31,32][:1+t%2]
                decisions.append(dict(turn_id=turn,prompt_ids=p,response_ids=r,response_mask=[1]*len(r),
                    response_logprobs=[-.5]*len(r),position_ids=[list(range(len(p)+len(r)))]*4,
                    images=[],image_grid_thw=[],mm_processor_kwargs={},raw_prompt='fixture'))
            traj.append(dict(group_uid=f'g{g}',trajectory_uid=f'g{g}-t{t}',trial_index=t,policy_version=0,
                reward=float(t<g+1),result={'valid':True,'success_at_stop':t<g+1},decisions=decisions))
    return traj


class Contracts(unittest.TestCase):
    def test_layout_matches_virtual_eight_ranks(self):
        for size in [256,512,768,2304,2560,5120]:
            # Oracle follows actual upstream splitting: whole batch / DP8, then local chunks of32.
            virtual=[list(range(r*size//8,(r+1)*size//8)) for r in range(8)]
            expected=[sum([rows[k:k+32] for rows in virtual],[]) for k in range(0,size//8,32)]
            self.assertEqual(p13_minibatches(size),expected)
            for dp in [2,4,8]:
                order=p13_dispatch_order(size,dp)
                self.assertEqual(sorted(order),list(range(size)))
                local=[order[r*size//dp:(r+1)*size//dp] for r in range(dp)]
                actual=[sum([rows[k:k+256//dp] for rows in local],[]) for k in range(0,size//dp,256//dp)]
                self.assertEqual(expected,actual)

    def test_small_probe_keeps_complete_groups_and_minibatches(self):
        c=build('probe',batch_size=8,rollout_n=4)
        mini=c.actor_rollout_ref.actor.ppo_mini_batch_size*c.actor_rollout_ref.rollout.n
        b=flatten(fixtures(n=4,groups=8),8,4,mini=mini)
        self.assertEqual(mini,32)
        self.assertEqual(len(b),64)
        self.assertEqual(len(p13_minibatches(len(b),mini)),2)
        order=p13_dispatch_order(len(b),4,mini)
        local=[order[r*len(b)//4:(r+1)*len(b)//4] for r in range(4)]
        actual=[sum([rows[k:k+8] for rows in local],[]) for k in range(0,len(b)//4,8)]
        self.assertEqual(actual,p13_minibatches(len(b),mini))
        real=sum(len(t['decisions']) for t in fixtures(n=4,groups=8))
        self.assertEqual(int(b.batch['response_mask'][real:].sum()),0)

    def test_old_anchor_and_update_keep_identical_micro_groups(self):
        from unittest.mock import patch
        from verl.protocol import DataProto
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer
        from simplevla.rl_verl.trainer_adapter import H1Trainer
        for mini in (32,256):
            trainer=H1Trainer.__new__(H1Trainer)
            trainer.config=build('alignment',batch_size=8 if mini==32 else 32,rollout_n=4 if mini==32 else 8)
            trainer.actor_rollout_wg=object()
            trainer._get_dp_size=lambda *_:4
            size=mini*3
            batch=DataProto.from_dict(tensors={'row_number':torch.arange(size)[:,None]})
            seen=[]
            def compute(_trainer,dispatched):
                seen.extend(dispatched.batch['row_number'][:,0].tolist())
                return DataProto.from_dict(tensors={'old_log_probs':dispatched.batch['row_number'].float()}),0.
            with patch.object(RayPPOTrainer,'_compute_old_log_prob',compute):
                old,_=trainer._compute_old_log_prob(batch)
            self.assertEqual(seen,p13_dispatch_order(size,4,mini))
            torch.testing.assert_close(old.batch['old_log_probs'],batch.batch['row_number'].float())

    def test_comparison_reuses_recorded_group_identity_and_rejects_reordering(self):
        from simplevla.rl_verl.comparison import group_identity,verify_step
        from simplevla.rl_verl.dataset import LiberoDataset
        from verl.trainer.main_ppo import create_rl_sampler
        from verl.utils.dataset.rl_dataset import collate_fn
        c=build('independent-comparison-run',total_steps=6,
                overrides=['simplevla.comparison_reference_run=p13-h1-four-a800'])
        d=LiberoDataset(c.data.train_files)
        loader=StatefulDataLoader(d,sampler=create_rl_sampler(c.data,d),batch_size=32,
                                 drop_last=True,num_workers=0,collate_fn=collate_fn)
        extras=list(next(iter(loader))['extra_info'])
        uids=[group_identity(c,1,i,e['cell_key']) for i,e in enumerate(extras)]
        self.assertEqual(uids[0],'2b9cbf0fe35c4da0f51877e5')
        verify_step(c,1,extras,uids)
        wrong=deepcopy(extras);wrong[0],wrong[1]=wrong[1],wrong[0]
        with self.assertRaises(RuntimeError):verify_step(c,1,wrong,uids)
        with self.assertRaises(RuntimeError):verify_step(c,1,extras,['new-run-id']+uids[1:])

    def test_advantage_unique_trajectory_votes_and_zero_groups(self):
        for successes in range(9):
            rewards=[];groups=[];trajs=[]
            for t in range(8):
                for _ in range(t+1):
                    rewards.append(float(t<successes));groups.append('g');trajs.append(str(t))
            rewards=torch.tensor(rewards)[:,None];mask=torch.ones_like(rewards)
            actual,_=compute_grpo_trajectory_advantage(rewards,mask,np.array(groups),np.array(trajs))
            mean=successes/8
            std=math.sqrt((successes*(1-mean)**2+(8-successes)*mean**2)/7)
            expected=(rewards-mean)/(std+1e-6)
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)

    def test_ppo_loss_and_grad_against_scalar_oracle(self):
        old=torch.zeros(3,4)
        x=torch.tensor([[-30.,-1.,0.,.3],[2.,30.,-.3,.1],[.8,-.5,.01,.5]],requires_grad=True)
        adv=torch.tensor([[1.,-1.,0.,1.],[-2.,-1.,1.,0.],[.5,-.5,2.,-2.]])
        mask=torch.tensor([[1,1,1,1],[1,1,1,0],[1,0,0,0]])
        cfg=build('unit-test').actor_rollout_ref.actor
        cfg.global_batch_info={}
        loss,_=compute_policy_loss_vanilla(old,x,adv,mask,config=cfg)
        expected=[]
        for i,j in zip(*torch.where(mask)):
            ratio=torch.exp(x[i,j].clamp(-20,20));a=adv[i,j]
            term=torch.maximum(-a*ratio,-a*ratio.clamp(.8,1.2))
            if a<0:term=torch.minimum(-a*3,term)
            expected.append(term)
        ref=torch.stack(expected).mean()
        torch.testing.assert_close(loss,ref)
        torch.testing.assert_close(torch.autograd.grad(loss,x,retain_graph=True)[0],torch.autograd.grad(ref,x)[0])

    def test_flatten_padding_and_invalid_groups(self):
        t=fixtures();b=flatten(t,2,8,0)
        real=sum(len(x['decisions']) for x in t)
        self.assertEqual(len(b),256)
        self.assertEqual(int(b.batch['response_mask'][real:].sum()),0)
        self.assertEqual(int(b.batch['rm_scores'][real:].sum()),0)
        for mutate in ['missing','duplicate','stale','overflow','wrong_reward']:
            bad=deepcopy(t)
            if mutate=='missing':bad.pop()
            if mutate=='duplicate':bad[-1]=bad[0]
            if mutate=='stale':bad[0]['policy_version']=1
            if mutate=='overflow':bad[0]['decisions'][0]['prompt_ids']=[1]*7425
            if mutate=='wrong_reward':bad[0]['reward']=0.
            with self.assertRaises(ValueError,msg=mutate):flatten(bad,2,8,0)

    def test_sampler_resume_inside_and_across_epoch(self):
        def loader():
            ds=list(range(840));g=torch.Generator().manual_seed(42)
            return StatefulDataLoader(ds,sampler=RandomSampler(ds,generator=g),batch_size=32,drop_last=True,num_workers=0)
        for after in [1,25,26]:
            a=loader();it=iter(a)
            for _ in range(after):next(it)
            state=a.state_dict()
            following=list(it)
            if not following:following=list(a)
            b=loader();b.load_state_dict(state)
            recovered=list(b)
            if not recovered:recovered=list(b)
            self.assertEqual([v.tolist() for v in following],[v.tolist() for v in recovered])

    def test_configuration_rejects_protocol_drift(self):
        for key,value in [('actor_rollout_ref.rollout.tensor_model_parallel_size',1),
                          ('actor_rollout_ref.actor.shuffle',True),('trainer.balance_batch',True)]:
            c=build('unit-test');OmegaConf.update(c,key,value)
            with self.assertRaises(ValueError):validate(c)
        c=build('unit-test',total_steps=30)
        self.assertGreaterEqual(c.trainer.total_epochs,2)

    def test_dataset_and_seed_stability(self):
        from simplevla.rl_verl.dataset import LiberoDataset
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.protocol import DataProto
        c=build('unit-test');d=LiberoDataset(c.data.train_files)
        b=DataProto.from_single_dict(collate_fn([d[i] for i in range(32)]))
        self.assertEqual(len(b.batch),32)
        self.assertEqual(len(b.repeat(8,True)),256)
        seeds={seed_for(42,1,'g',t,k) for t in range(8) for k in range(20)}
        self.assertEqual(len(seeds),160)


if __name__=='__main__':unittest.main()
