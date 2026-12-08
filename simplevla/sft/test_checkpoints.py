"""Protect standalone models and foreign runs when pruning new optimizer states."""

from pathlib import Path
import tempfile
import unittest

from simplevla.eval.contract import read_result, write_json
from simplevla.sft.checkpoints import retain_latest_optimizer


class RetentionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.out = self.root / 'run'
        self.out.mkdir()
        write_json(self.out / 'sft_run.json', {'optimizer_state_retention': 'latest'})
        self.first = self.checkpoint(self.out, 1)
        self.second = self.checkpoint(self.out, 2)

    def checkpoint(self, out, epoch):
        checkpoint = out / 'checkpoints' / f'checkpoint-{epoch * 10}'
        tag = f'global_step{epoch * 10}'
        state = checkpoint / tag
        state.mkdir(parents=True)
        for name in ('config.json', 'trainer_state.json'):
            write_json(checkpoint / name, {})
        (checkpoint / 'model.safetensors').write_bytes(b'model bytes')
        (checkpoint / 'tokenizer.json').write_bytes(b'tokenizer bytes')
        (checkpoint / 'latest').write_text(tag)
        for rank in range(2):
            for kind in ('optim', 'model'):
                (state / f'zero_rank_{rank}_{kind}_states.pt').write_bytes(b'resume bytes')
        write_json(out / f'epoch-{epoch:03d}.json', {
            'epoch': epoch, 'step': epoch * 10, 'checkpoint': str(checkpoint)})
        return checkpoint

    def test_keeps_models_and_latest_resume_state_idempotently(self):
        retain_latest_optimizer(self.out, 2)
        retain_latest_optimizer(self.out, 2)
        self.assertFalse((self.first / 'global_step10').exists())
        self.assertFalse((self.first / 'latest').exists())
        self.assertTrue((self.second / 'global_step20').is_dir())
        self.assertEqual((self.second / 'latest').read_text(), 'global_step20')
        for checkpoint in (self.first, self.second):
            self.assertEqual((checkpoint / 'model.safetensors').read_bytes(), b'model bytes')
            self.assertEqual((checkpoint / 'tokenizer.json').read_bytes(), b'tokenizer bytes')

    def test_central_checkpoint_directory_prunes_only_old_optimizer(self):
        central = self.root / 'ckpt' / 'sft' / 'run'
        central.parent.mkdir(parents=True)
        (self.out / 'checkpoints').rename(central)
        self.first, self.second = (central / 'checkpoint-10', central / 'checkpoint-20')
        write_json(self.out / 'sft_run.json', {
            'optimizer_state_retention': 'latest', 'checkpoint_dir': str(central)})
        for epoch, checkpoint in ((1, self.first), (2, self.second)):
            marker = self.out / f'epoch-{epoch:03d}.json'
            state = read_result(marker)
            write_json(marker, {**state, 'checkpoint': str(checkpoint)})
        retain_latest_optimizer(self.out, 2)
        self.assertFalse((self.first / 'global_step10').exists())
        self.assertTrue((self.first / 'model.safetensors').is_file())
        self.assertTrue((self.second / 'global_step20').is_dir())

    def test_requires_opt_in(self):
        write_json(self.out / 'sft_run.json', {})
        with self.assertRaises(ValueError):
            retain_latest_optimizer(self.out, 2)
        self.assertTrue((self.first / 'global_step10').is_dir())

    def test_missing_new_optimizer_does_not_remove_old(self):
        (self.second / 'global_step20/zero_rank_1_optim_states.pt').unlink()
        with self.assertRaises(ValueError):
            retain_latest_optimizer(self.out, 2)
        self.assertTrue((self.first / 'global_step10').is_dir())

    def test_missing_model_does_not_remove_resume_state(self):
        (self.first / 'model.safetensors').unlink()
        with self.assertRaises(ValueError):
            retain_latest_optimizer(self.out, 2)
        self.assertTrue((self.first / 'global_step10').is_dir())

    def test_foreign_checkpoint_is_never_pruned(self):
        foreign = self.root / 'prior_run'
        foreign.mkdir()
        checkpoint = self.checkpoint(foreign, 1)
        write_json(self.out / 'epoch-001.json', {
            'epoch': 1, 'step': 10, 'checkpoint': str(checkpoint)})
        with self.assertRaises(ValueError):
            retain_latest_optimizer(self.out, 2)
        self.assertTrue((checkpoint / 'global_step10').is_dir())
        self.assertTrue((self.first / 'global_step10').is_dir())

    def test_symlink_resume_directory_is_never_pruned(self):
        actual = self.root / 'foreign_resume_state'
        (self.first / 'global_step10').rename(actual)
        (self.first / 'global_step10').symlink_to(actual, target_is_directory=True)
        with self.assertRaises(ValueError):
            retain_latest_optimizer(self.out, 2)
        self.assertEqual(len(list(actual.iterdir())), 4)


if __name__ == '__main__':
    unittest.main()
