import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace as NS
import unittest
import numpy as np
import torch
from ..contracts import write_json
from .checkpoint import publish, validate_checkpoint, retire_previous
from .storage import FinalReservation
from .state import driver_rng, preserved_driver_rng, state_digest
from .metrics import ContinuationLogger


def checkpoint_files(path):
    path=Path(path);(path/'actor/huggingface').mkdir(parents=True)
    for kind in ('model','optim','extra_state'):
        for rank in range(4): (path/'actor'/f'{kind}_world_size_4_rank_{rank}.pt').write_bytes(b'fixture-native-state')
    for name in ('data.pt','driver_rng.pt','metrics.json'): (path/name).write_bytes(b'fixture-driver-state')
    header=json.dumps({'weight':dict(dtype='BF16',shape=[1],data_offsets=[0,2])}).encode()
    (path/'actor/huggingface/model.safetensors').write_bytes(len(header).to_bytes(8,'little')+header+b'00')


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()
    def commit(self,step):
        pending=self.root/f'.pending_step_{step}';final=self.root/f'global_step_{step}'
        checkpoint_files(pending);publish(pending,final,dict(outer_step=step,optimizer_steps=step*10,world_size=4))
        return final

    def test_missing_native_shard_cannot_replace_old_checkpoint(self):
        old=self.commit(6);pending=self.root/'.pending_step_10';checkpoint_files(pending)
        (pending/'actor/optim_world_size_4_rank_2.pt').unlink()
        with self.assertRaises(RuntimeError): publish(pending,self.root/'global_step_10',dict(outer_step=10,world_size=4))
        self.assertTrue(old.exists());self.assertEqual((self.root/'latest_checkpointed_iteration.txt').read_text(),'6')

    def test_full_commit_and_corruption_detection(self):
        final=self.commit(10);self.assertEqual(validate_checkpoint(final,hashes=True)['outer_step'],10)
        (final/'actor/model_world_size_4_rank_0.pt').write_bytes(b'x'*len(b'fixture-native-state'))
        with self.assertRaises(RuntimeError): validate_checkpoint(final,hashes=True)

    def test_rotation_waits_for_new_commit_and_previous_evaluation(self):
        previous=self.commit(6);current=self.commit(10);run=self.root/'runs/new'
        c=NS(trainer=NS(default_local_dir=str(self.root)),simplevla=NS(resume_from_checkpoint=str(previous),run_dir=str(run),parent_run='parent'))
        with self.assertRaises(RuntimeError): retire_previous(c,previous,current)
        self.assertTrue(previous.exists())
        write_json(self.root/'runs/parent/evaluation/status.json',dict(stage='completed'))
        retire_previous(c,previous,current)
        self.assertFalse(previous.exists());self.assertTrue(current.exists())
        self.assertTrue((run/'lineage/retired-step-000006/commit.json').is_file())

    def test_reservation_exchanges_blocks_and_replenishes(self):
        reserve=FinalReservation(self.root,4*2**20);reserve.allocate()
        self.assertGreaterEqual(reserve.path.stat().st_blocks*512,reserve.capacity)
        output=self.root/'pending';output.mkdir()
        with reserve.consume(output): (output/'weights').write_bytes(b'0'*(2**20))
        self.assertEqual(reserve.path.stat().st_size,3*2**20)
        (output/'weights').unlink();reserve.replenish()
        self.assertEqual(reserve.path.stat().st_size,4*2**20)
        reserve.release();self.assertFalse(reserve.path.exists())

    def test_failed_save_retains_old_checkpoint(self):
        old=self.commit(6);reserve=FinalReservation(self.root,4*2**20);reserve.allocate()
        pending=self.root/'pending';pending.mkdir()
        with self.assertRaises(ValueError):
            with reserve.consume(pending):
                (pending/'partial').write_bytes(b'0'*(2**20));raise ValueError('simulated failed write')
        self.assertTrue(old.exists());self.assertEqual((self.root/'latest_checkpointed_iteration.txt').read_text(),'6')

    def test_rng_restored_on_evaluation_failure(self):
        before=state_digest(driver_rng())
        with self.assertRaises(ValueError):
            with preserved_driver_rng():
                random.random();np.random.random();torch.rand(3);raise ValueError('evaluation failed')
        self.assertEqual(before,state_digest(driver_rng()))

    def test_completed_metrics_are_not_misreported_as_recoverable(self):
        c=dict(simplevla=dict(run_dir=str(self.root/'run')),trainer=dict(default_local_dir=str(self.root/'weights'),total_training_steps=30))
        logger=ContinuationLogger('test','test',['console'],c)
        logger.log({'rollout/reward_mean':.5,'actor/entropy':.01},7)
        status=json.loads((self.root/'run/training_status.json').read_text())
        self.assertEqual((status['completed_step'],status['recoverable_step']),(7,6))
        self.assertEqual(logger.identity['published_step'],7)
        with self.assertRaises(RuntimeError): logger.log({'rollout/reward_mean':.4},7)

    def legacy_config(self):
        # Test the historical 6 -> 30 driver independently of any private
        # run directory or the new deployment's latest-only retention policy.
        from unittest.mock import patch
        from omegaconf import OmegaConf
        from .. import configuration
        from . import config
        with patch.object(configuration, 'HOST', {}):
            parent = configuration.build(config.DEFAULT_PARENT, micro=4, total_steps=6)
            write_json(self.root/'runs'/config.DEFAULT_PARENT/'resolved_config.json',
                       OmegaConf.to_container(parent, resolve=True))
            with patch.object(config, 'STORAGE', self.root), patch.object(configuration, 'PATHS', {}):
                return config.build()

    def test_evaluation_does_not_sleep_an_already_sleeping_engine(self):
        from unittest.mock import Mock,patch
        from .trainer import ContinuationTrainer
        c=self.legacy_config();c.simplevla.run_dir=str(self.root/'run')
        trainer=ContinuationTrainer.__new__(ContinuationTrainer)
        trainer.config=c;trainer.global_steps=6
        trainer.train_dataloader=Mock();trainer.train_dataloader.state_dict.return_value={'cursor':192}
        trainer.actor_rollout_wg=Mock()
        trainer.actor_rollout_wg.hold_rng.return_value=['rng0','rng1','rng2','rng3']
        trainer.actor_rollout_wg.restore_rng.return_value=['rng0','rng1','rng2','rng3']
        trainer.actor_rollout_wg.set_actor_device.return_value=[{'phase_device':'cpu'}]
        trainer.checkpoint_manager=Mock()
        trainer.checkpoint_manager.sleep_replicas.side_effect=AssertionError('double sleep is invalid')
        out=self.root/'run/acceptance/eval-smoke'
        write_json(out/'status.json',{'stage':'completed','valid':2})
        process=Mock();process.wait.return_value=0;process.poll.return_value=0
        with patch('subprocess.Popen',return_value=process): trainer._evaluate_boundary(self.root,smoke=True)
        trainer.checkpoint_manager.sleep_replicas.assert_not_called()
        trainer.actor_rollout_wg.restore_rng.assert_called_once()
        self.assertTrue((out/'training_state_preserved.json').is_file())

    def test_cadence_and_numerical_implementation_unchanged(self):
        from .trainer import ContinuationTrainer
        from ..trainer_adapter import H1Trainer
        c=self.legacy_config()
        self.assertEqual([s for s in range(7,31) if s%c.trainer.save_freq==0],[10,20,30])
        self.assertEqual(c.simplevla.checkpoint_policy,'evaluation_boundaries')
        self.assertIs(ContinuationTrainer._update_actor,H1Trainer._update_actor)
        self.assertIs(ContinuationTrainer._compute_old_log_prob,H1Trainer._compute_old_log_prob)
        self.assertEqual((c.data.train_batch_size,c.actor_rollout_ref.rollout.n,c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu),(32,8,4))


if __name__=='__main__': unittest.main()
