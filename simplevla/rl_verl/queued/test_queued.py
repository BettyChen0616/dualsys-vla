import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .queue import gpu_ready
from .config import build


class QueueTests(unittest.TestCase):
    def test_busy_or_missing_gpu_never_launches(self):
        rows = [[str(i), f'gpu{i}', '0', '0'] for i in range(8)]
        self.assertTrue(gpu_ready(rows, []))
        self.assertFalse(gpu_ready(rows[:3], []))
        self.assertFalse(gpu_ready(rows, [['gpu2', '123']]))
        self.assertTrue(gpu_ready(rows, [['gpu4', '123']]))
        rows[0][2] = '513'
        self.assertFalse(gpu_ready(rows, []))
        rows[0][2] = '0'; rows[3][3] = '100'
        self.assertFalse(gpu_ready(rows, []))

    def test_probe_missing_or_changed_image_rejected_before_training(self):
        import hashlib
        from .probe_data import validate_bundle
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image = root/'image.jpg'; image.write_bytes(b'sealed-image')
            batch = root/'batch.jsonl'
            batch.write_text(''.join(json.dumps({'images':[{'path':str(image)}]*n})+'\n' for n in (2,4,6)))
            manifest = {'files':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                                 for p in (image,batch)}}
            (root/'manifest.json').write_text(json.dumps(manifest))
            self.assertTrue(validate_bundle(batch)['passed'])
            image.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'Probe file changed'):
                validate_bundle(batch)
            image.unlink()
            with self.assertRaises(FileNotFoundError):
                validate_bundle(batch)

    def test_configuration_has_no_intermediate_resume(self):
        c = build('unit-queued')
        self.assertEqual(c.trainer.total_training_steps, 100)
        self.assertEqual(c.trainer.resume_mode, 'disable')
        self.assertEqual(list(c.simplevla.evaluation_steps), list(range(10,101,10)))
        self.assertEqual(c.data.train_batch_size * c.actor_rollout_ref.rollout.n, 256)
        self.assertTrue(str(c.actor_rollout_ref.model.path).endswith('checkpoint-8320'))

    def test_export_only_restores_rng_and_save_policy_on_failure(self):
        from .worker import export_only
        manager = SimpleNamespace(checkpoint_save_contents=['model','optimizer','extra'],
                                  get_rng_state=lambda: {'seed':42}, load_rng_state=Mock(),
                                  processing_class=SimpleNamespace())
        observed = []
        def save(*args, **kwargs):
            observed.append(list(manager.checkpoint_save_contents))
            raise RuntimeError('export failed')
        worker = SimpleNamespace(actor=SimpleNamespace(engine=SimpleNamespace(checkpoint_manager=manager),
                                                        save_checkpoint=save))
        with self.assertRaisesRegex(RuntimeError, 'export failed'):
            export_only(worker, '/unused', 10)
        self.assertEqual(observed, [['hf_model']])
        self.assertEqual(manager.checkpoint_save_contents, ['model','optimizer','extra'])
        self.assertFalse(hasattr(manager, 'hf_export_dtype'))
        manager.load_rng_state.assert_called_once_with({'seed':42})

    def test_failed_eval_still_cleans_only_temporary_weights(self):
        from .trainer import FinalOnlyTrainer
        from ..continuation.storage import FinalReservation
        from contextlib import nullcontext
        with TemporaryDirectory() as temp:
            root = Path(temp)
            c = build('unit-queued')
            c.trainer.default_local_dir = str(root/'weights')
            c.simplevla.run_dir = str(root/'logs')
            c.simplevla.checkpoint_estimated_bytes = 8192
            c.simplevla.inference_estimated_bytes = 8192
            reserve = FinalReservation.for_config(c); reserve.allocate()
            protected = root/'weights/global_step_100'; protected.mkdir()
            (protected/'sentinel').write_text('keep')
            fake = SimpleNamespace(config=c, global_steps=10, optimizer_steps=5,
                                   actor_rollout_wg=SimpleNamespace(export_evaluation=Mock()),
                                   _evaluate_boundary=Mock(side_effect=RuntimeError('evaluation failed')))
            with patch('simplevla.rl_verl.queued.trainer.validate_export'), \
                 patch('simplevla.rl_verl.queued.trainer.preserved_driver_rng', return_value=nullcontext()):
                with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
                    FinalOnlyTrainer._temporary_evaluation(fake)
            self.assertFalse((root/'weights/global_step_10').exists())
            self.assertTrue((protected/'sentinel').exists())
            self.assertEqual(reserve.path.stat().st_size, reserve.capacity)

    def test_evaluation_supports_100_steps_without_claiming_recovery(self):
        from omegaconf import OmegaConf
        from ..configuration import STORAGE
        from ..continuation import evaluation
        with TemporaryDirectory() as temp:
            project = Path(temp)/'code/dualsys-vla'
            store = project.parent/'dualsys-storage'
            project.mkdir(parents=True)
            run = store/'runs/unit-evaluation'
            run.mkdir(parents=True)
            (store/'data').symlink_to(STORAGE/'data', target_is_directory=True)
            c = build('unit-evaluation')
            c.trainer.default_local_dir = str(Path(temp)/'ckpt/unit-evaluation')
            (run/'resolved_config.json').write_text(json.dumps(OmegaConf.to_container(c, resolve=True)))
            with patch.object(evaluation, 'ROOT', project):
                for step in (10, 40, 90):
                    evaluation.prepare('unit-evaluation', step)
                    self.assertTrue(evaluation.PLAN['temporary_inference_only'])
                    self.assertEqual(sum(d['expected'] for d in evaluation.PLAN['datasets']), 960)
                    self.assertFalse(any(d['record_video'] for d in evaluation.PLAN['datasets']))
                evaluation.prepare('unit-evaluation', 100)
                self.assertFalse(evaluation.PLAN['temporary_inference_only'])
                evaluation.prepare('unit-evaluation', 0, smoke=True)
                self.assertEqual(sum(d['expected'] for d in evaluation.PLAN['datasets']), 2)
                with self.assertRaises(ValueError):
                    evaluation.prepare('unit-evaluation', 15)

    def test_only_final_boundary_writes_recovery(self):
        from .trainer import FinalOnlyTrainer
        from ..contracts import write_json
        with TemporaryDirectory() as temp:
            c = build('unit-queued'); c.simplevla.run_dir = temp
            write_json(Path(temp)/'acceptance/gates.json', {'source_fingerprint':'accepted'})
            fake = SimpleNamespace(config=c, global_steps=10, total_training_steps=100,
                                   _temporary_evaluation=Mock())
            with patch('simplevla.rl_verl.queued.trainer.source_fingerprint', return_value='accepted'):
                FinalOnlyTrainer._save_checkpoint(fake)
            fake._temporary_evaluation.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
