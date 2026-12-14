"""Guard retry limits, split priority, resume accounting, and success filtering."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from simplevla.eval.contract import Cell
from simplevla.sft.collect_pro import Collection, Quotas, quality, project_usage_bytes


def cells():
    return [Cell('libero-pro', 'libero_spatial_swap', 0, seed, seed, 'a' * 64)
            for seed in range(11, 50)]


class QuotaTests(unittest.TestCase):
    def attempt(self, q, cell, number, accepted=False):
        identity = f'{cell.key}/{number}'
        start = dict(event='start', identity=identity, cell=cell.key, attempt=number)
        done = dict(event='done', identity=identity, accepted=accepted)
        q.apply(start)
        q.apply(done)
        return start, done

    def test_four_failures_then_next_seed_and_one_accepted_per_seed(self):
        q = Quotas(cells())
        key = ('libero_spatial_swap', 0)
        for attempt in range(4):
            cell, n = q.next(key)
            self.assertEqual((cell.seed, n), (11, attempt))
            self.attempt(q, cell, n)
        cell, n = q.next(key)
        self.assertEqual((cell.seed, n), (12, 0))
        self.attempt(q, cell, n, accepted=True)
        self.assertEqual(q.next(key)[0].seed, 13)

    def test_fallback_after_preferred_exhausted_and_stop_at_ten(self):
        q = Quotas(cells())
        key = ('libero_spatial_swap', 0)
        for _ in range(40):
            cell, n = q.next(key)
            self.assertLessEqual(cell.seed, 20)
            self.attempt(q, cell, n)
        self.assertEqual(q.next(key)[0].seed, 21)
        for expected in range(21, 31):
            cell, n = q.next(key)
            self.assertEqual(cell.seed, expected)
            self.attempt(q, cell, n, True)
        self.assertIsNone(q.next(key))
        self.assertEqual(len(q.selected(key)), 10)

    def test_resume_counts_inflight_start_toward_four_attempt_cap(self):
        q = Quotas(cells())
        first = cells()[0]
        ledger = []
        for n in range(3):
            ledger.extend(self.attempt(q, first, n))
        ledger.append(dict(event='start', identity=f'{first.key}/3', cell=first.key, attempt=3))
        resumed = Quotas(cells())
        for row in ledger:
            resumed.apply(row)
        self.assertEqual(resumed.next((first.suite, first.task_id))[0].seed, 12)

    def test_exhaustion_never_uses_seed50_or_evaluation_seeds(self):
        q = Quotas(cells())
        task = ('libero_spatial_swap', 0)
        for _ in range(39 * 4):
            cell, n = q.next(task)
            self.assertTrue(11 <= cell.seed <= 49)
            self.attempt(q, cell, n)
        self.assertIsNone(q.next(task))

    def test_all_libero10_variants_have_600_steps(self):
        run = object.__new__(Collection)
        run.bank = Path('/bank')
        for variant in ('swap', 'object', 'lan', 'task'):
            cell = Cell('libero-pro', f'libero_10_{variant}', 0, 11, 11, 'a' * 64)
            cmd = run.command(cell, Path('/episode'))
            self.assertEqual(cmd[cmd.index('--max-steps') + 1], '600')


class QualityTests(unittest.TestCase):
    def test_requires_stop_images_complete_and_nontrivial_success(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            cell = cells()[0]
            result = dict(valid=True, success_at_stop=True, protocol_errors=0,
                          init_state_sha256=cell.init_sha256, first_success_step=10, turns=1)
            turn = dict(tool='stop', arguments={}, decision='The bowl is on the plate.',
                        images=[dict(path='front.jpg')])
            (folder / 'result.json').write_text(json.dumps(result))
            (folder / 'trajectory.jsonl').write_text(json.dumps(turn) + '\n')
            (folder / 'episode.mp4').write_bytes(b'video')
            self.assertFalse(quality(folder, cell)[0])
            (folder / 'front.jpg').write_bytes(b'image')
            self.assertTrue(quality(folder, cell)[0])
            result['first_success_step'] = 0
            (folder / 'result.json').write_text(json.dumps(result))
            self.assertFalse(quality(folder, cell)[0])
            result.update(first_success_step=10, success_at_stop=False, ever_success=True)
            (folder / 'result.json').write_text(json.dumps(result))
            self.assertFalse(quality(folder, cell)[0])



class StorageTests(unittest.TestCase):
    def test_vanished_temporary_directory_does_not_abort_measurement(self):
        scan = SimpleNamespace(returncode=1, stdout="268000000000\t/project\n",
                               stderr="du: cannot access '/project/tmp/env': No such file or directory\n")
        with patch('simplevla.sft.collect_pro.subprocess.run', return_value=scan):
            used, warnings = project_usage_bytes(Path('/project'))
        self.assertEqual(used, 268000000000)
        self.assertEqual(len(warnings), 1)

    def test_incomplete_or_permission_denied_scan_is_not_trusted(self):
        for stdout, stderr in [
                ("100\t/project\n", "du: cannot read directory '/project/private': Permission denied\n"),
                ("", "du: cannot access '/project': No such file or directory\n"),
                ("100\t/wrong-path\n", "")]:
            with self.subTest(stdout=stdout, stderr=stderr):
                scan = SimpleNamespace(returncode=1, stdout=stdout, stderr=stderr)
                with patch('simplevla.sft.collect_pro.subprocess.run', return_value=scan):
                    with self.assertRaises((OSError, ValueError)):
                        project_usage_bytes(Path('/project'))

    def test_failed_scan_pauses_then_recovers_without_disabling_disk_floor(self):
        run = object.__new__(Collection)
        run.out = Path('/project')
        run.last_storage_check = 0
        run.project_used_bytes = 268000000000
        run.storage_check_error = None
        run.plan = dict(project_budget_bytes=300000000000)
        with patch('simplevla.sft.collect_pro.time.monotonic', return_value=200), \
             patch('simplevla.sft.collect_pro.project_usage_bytes', side_effect=OSError('scan failed')):
            self.assertEqual(run.storage_headroom(), ('paused_storage_check', 0.0))
        self.assertIsNone(run.project_used_bytes)
        self.assertIn('scan failed', run.storage_check_error)
        with patch('simplevla.sft.collect_pro.time.monotonic', return_value=231), \
             patch('simplevla.sft.collect_pro.project_usage_bytes', return_value=(268000000000, [])), \
             patch('simplevla.sft.collect_pro.shutil.disk_usage', return_value=SimpleNamespace(free=30 * 2**30)):
            self.assertEqual(run.storage_headroom(), ('collecting', 30))
        self.assertIsNone(run.storage_check_error)
        with patch('simplevla.sft.collect_pro.time.monotonic', return_value=232), \
             patch('simplevla.sft.collect_pro.shutil.disk_usage', return_value=SimpleNamespace(free=11 * 2**30)):
            self.assertEqual(run.storage_headroom(), ('paused_low_disk', 11))


class HostTests(unittest.TestCase):
    def test_weighted_physical_gpu_slots_and_standalone_mode(self):
        rows = [Cell('libero-pro', f'libero_{base}_{variant}', task, 11, 11, 'a' * 64)
                for base in ('spatial', 'object', 'goal', '10')
                for variant in ('swap', 'object', 'lan', 'task') for task in range(10)]
        slots = [0, 0, 1, 1, 2, 2, 3, 3] + [4] * 8
        with tempfile.TemporaryDirectory() as temp, \
             patch('simplevla.sft.collect_pro.read_cells', return_value=rows), \
             patch('simplevla.sft.collect_pro.sha', return_value='a' * 64), \
             patch('simplevla.sft.collect_pro.read_result', return_value={'excluded': []}):
            run = Collection(Path(temp), Path('/bank'), config=dict(
                planner_gpus=[0, 1, 2, 3], sam_gpu=4, pi_gpu=4, render_slots=slots))
            self.assertIsNone(run.prior)
            self.assertEqual(run.gpus, [0, 1, 2, 3, 4])
            self.assertEqual(run.plan['parallel'], 16)
            self.assertEqual(run.plan['vllm_max_num_seqs'], 16)
            self.assertEqual(run.plan['render_slots'], slots)
            with self.assertRaisesRegex(ValueError, 'Unknown host settings'):
                Collection(Path(temp), Path('/bank'), config={'temperature': 1})


if __name__ == '__main__':
    unittest.main()
