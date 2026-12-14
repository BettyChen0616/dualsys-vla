"""CPU regression checks for host adaptation and fail-closed launch."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .deployment import load_host
from .host_entry import dependency_report, require_idle


class DeploymentTests(unittest.TestCase):
    def test_a800_default_does_not_read_host_files(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_host(), {})

    def test_only_authorized_four_gpus(self):
        data=json.loads(Path(__file__).with_name('roilab201.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'host.json'
            for bad in ([0,1,2,3,4], [1,2,3,4], [0,1]):
                p.write_text(json.dumps(dict(data,gpus=bad)))
                with self.assertRaises(ValueError):load_host(p)
            p.write_text(json.dumps(data))
            self.assertEqual(load_host(p)['envs'],32)

    def test_busy_gpu_refuses_launch_without_signals(self):
        with patch('subprocess.check_output',return_value='0, 21000\n1, 20\n2, 0\n3, 0\n4, 18000\n'):
            with self.assertRaisesRegex(RuntimeError,'no processes were stopped'):require_idle()
        with patch('subprocess.check_output',return_value='0, 5\n1, 5\n2, 5\n3, 5\n4, 18000\n'):
            require_idle()

    def test_base_checkout_is_not_accepted_as_patched(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'verl/trainer/ppo/ray_trainer.py';p.parent.mkdir(parents=True)
            p.write_text('class RayPPOTrainer:\n    pass\n')
            from .contracts import VERL_SHA
            with patch('subprocess.check_output',side_effect=[VERL_SHA+'\n',b'']):
                r=dependency_report(d)
            self.assertFalse(r['adapter_hooks_present'])
            self.assertEqual(len(r['missing_adapter_hooks']),3)

    def test_host_micro_and_rollout_contract(self):
        from .configuration import build, HOST
        if not HOST:self.skipTest('requires explicit local host profile')
        c=build('host-contract')
        self.assertEqual(c.data.train_batch_size*c.actor_rollout_ref.rollout.n,256)
        self.assertEqual(c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,1)
        self.assertEqual(c.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,1)
        self.assertEqual(c.simplevla.envs,32)
        self.assertGreaterEqual(c.ray_kwargs.ray_init.num_cpus,c.simplevla.envs+13)
        self.assertEqual(c.actor_rollout_ref.rollout.tensor_model_parallel_size,4)
        self.assertEqual(c.actor_rollout_ref.rollout.gpu_memory_utilization,.30)
        self.assertEqual(c.simplevla.storage_scope[1],c.trainer.default_local_dir)
        with self.assertRaisesRegex(ValueError,'micro shapes'):
            build('bad-micro',overrides=['actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2'])
        with self.assertRaisesRegex(ValueError,'CPU pool'):
            build('bad-cpu-pool',overrides=['ray_kwargs.ray_init.num_cpus=32'])

    def test_storage_quota_is_per_run(self):
        from .preflight import space
        from omegaconf import OmegaConf
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'logs').mkdir();(p/'weights').mkdir()
            c=OmegaConf.create({'simplevla':{'storage_scope':[str(p/'logs'),str(p/'weights')],
                'project_budget_bytes':1000000,'checkpoint_estimated_bytes':100,'min_free_gib':0}})
            r=space(c)
            self.assertLess(r['project_used_bytes'],1000000)


if __name__=='__main__':unittest.main()
