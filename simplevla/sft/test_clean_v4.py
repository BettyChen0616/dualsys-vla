"""Regression tests for information boundaries and supervision gates."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from PIL import Image

from simplevla.sft.clean_teacher import file_hash, read_rows, write_rows
from simplevla.sft.clean_v4 import (AUDIT_PROMPT, build_context, decision_check,
                                  process_episode, visible_receipt, normalize_format)


class FakeTeacher:
    def __init__(self, stop_verified=True):
        self.requests = []
        self.stop_verified = stop_verified

    def ask(self, system, payload, images, **kwargs):
        self.requests.append((system, deepcopy(payload), deepcopy(images)))
        audit = system == AUDIT_PROMPT
        context = payload['context_before' if audit else 'context']
        stop = payload['recorded_call']['tool'] == 'stop'
        status = 'confirmed' if stop else 'pending'
        condition = {'goal': 'can inside basket', 'status': status,
                     'evidence': 'front observation shows can resting inside basket' if stop else 'can on table'}
        if audit:
            return {'label': 'keep', 'rationale_supported': True, 'evidence': 'visible object evidence',
                    'progress': 'progress', 'recovery_effective': False,
                    'stop_verified': stop and self.stop_verified, 'conditions': [condition]}, 'audit-key'
        lines = []
        if context['assess_previous_action']:
            lines.append('Action assessment: ' + json.dumps({'status': 'completed', 'evidence': 'visible progress'}))
        if not context['goal_state'] or stop:
            lines.append('Goal updates: ' + json.dumps([condition]))
        lines.append('Subtask: ' + payload['fixed_subtask'])
        return {'label': 'keep', 'evidence': 'visible object evidence', 'decision': '\n'.join(lines),
                'changed': True, 'change_reason': 'migration', 'conditions': [condition],
                'recovery': 'none', 'previous_effect': 'progress'}, 'causal-key'


class CleaningTests(unittest.TestCase):
    def test_format_cleanup_keeps_factual_goal_text(self):
        goal_line = 'Goal updates: [{"goal":"can inside basket","status":"pending","evidence":"can on table"}]'
        answer = {'decision': 'Action assessment: {"status":"completed","evidence":"irrelevant after SAM"}\n'
                  + goal_line + '\nSubtask: an unexecuted move', 'label': 'keep'}
        cleaned = normalize_format(answer, {'assess_previous_action': False}, 'Grasp the can.')
        self.assertEqual(cleaned['decision'], goal_line + '\nSubtask: Grasp the can.')
        self.assertEqual(len(cleaned['mechanical_edits']), 2)
        self.assertIn('an unexecuted move', answer['decision'])

    def test_sdk_timeout_uses_rollout_budget_handler(self):
        import httpx
        from openai import APITimeoutError
        from simplevla.harness.planners import ChatPlanner
        planner = object.__new__(ChatPlanner)
        planner.model, planner.system, planner.tools = 'local', 'test', []
        planner.client = MagicMock()
        planner.client.chat.completions.create.side_effect = APITimeoutError(
            request=httpx.Request('POST', 'http://127.0.0.1/v1/chat/completions'))
        with self.assertRaises(TimeoutError):
            planner({}, [], .01)

    def test_context_is_allowlisted_and_masks_do_not_remove_history(self):
        observation = {'observation_id': 10}
        history = [{'tool': 'vla', 'arguments': {'instruction': 'pick', 'duration_s': 1.0},
                    'subtask': 'pick', 'receipt': {'status': 'executed'}, 'decision': 'failed pick'}]
        context = build_context('task', observation, [observation], history, {})
        self.assertTrue(context['assess_previous_action'])
        self.assertEqual(context['previous_action']['subtask'], 'pick')
        self.assertEqual(context['recent_turns'][0]['decision'], 'failed pick')
        history[0]['tool'] = 'sam'
        self.assertFalse(build_context('task', observation, [observation], history, {})['assess_previous_action'])
        self.assertNotIn('final_step_check', context)

    def test_oracle_and_synthetic_fields_are_removed_recursively(self):
        receipt = {'status': 'budget', 'executed': False, 'success': True,
                   'action_feedback': {'reward': 1, 'execution': {'truncated': True}}}
        self.assertEqual(visible_receipt(receipt), {'status': 'budget', 'executed': False,
                         'action_feedback': {'execution': {'truncated': True}}})

    def exercise(self, stop_verified=True, repair=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / 'source'
        source.mkdir()
        (source / 'frames').mkdir()
        (root / 'derived_trajectories').mkdir()
        turns = []
        for index, (obs_id, tool) in enumerate(((0, 'vla'), (20, 'stop'))):
            observation = {'observation_id': obs_id, 'eef_xyz_m': [0.0, 0.0, 0.2 + index * .1],
                           'gripper_qpos': [0.04, -0.04]}
            images = []
            for camera in ('front', 'wrist'):
                path = source / 'frames' / f'{obs_id:05d}_{camera}.jpg'
                Image.new('RGB', (64, 64), (10 + index * 80, 50, 20)).save(path)
                images.append({'path': str(path), 'label': f'observation {obs_id} {camera}'})
            args = {'instruction': 'Pick up the can.', 'duration_s': 1.0} if tool == 'vla' else {}
            turns.append({'turn': index, 'context': {'task': 'put the can inside basket',
                           'current_observation': observation, 'final_step_check': {'instruction': 'stop now'}},
                          'images': images, 'tool': tool, 'arguments': args,
                          'raw_arguments': json.dumps(args), 'decision': 'original',
                          'receipt': {'status': 'executed', 'steps': 20} if tool == 'vla' else
                                     {'status': 'stopped', 'success': True}, 'result_observation_id': 20})
        write_rows(source / 'trajectory.jsonl', turns)
        candidate = {'id': 'abc', 'cell': 'libero/libero_object/t000_i000_s0', 'suite': 'libero_object',
                     'episode_dir': str(source), 'source_files': {}, 'stop_repair_only': repair,
                     'allowed_turns': [1] if repair else None}
        teacher = FakeTeacher(stop_verified)
        summary = process_episode(candidate, root, teacher)
        derived = read_rows(root / 'derived_trajectories/abc/trajectory.jsonl')
        # The first editor sees neither the current execution receipt nor the future frame.
        causal_requests = [(p, images) for system, p, images in teacher.requests if system != AUDIT_PROMPT]
        self.assertNotIn('actual_receipt_after', causal_requests[0][0])
        self.assertTrue(all('observation 0 ' in p['label'] for p in causal_requests[0][1]))
        self.assertNotIn('final_step_check', causal_requests[0][0]['context'])
        self.assertEqual(derived[0]['arguments'], turns[0]['arguments'])
        self.assertIn('action_feedback', causal_requests[1][0]['context']['recent_turns'][0]['receipt'])
        self.assertEqual(derived[1]['context']['goal_state']['can inside basket']['status'], 'pending')
        return summary, derived

    def test_causal_feedback_and_verified_stop(self):
        summary, derived = self.exercise()
        self.assertTrue(summary['accepted'])
        self.assertEqual(summary['supervised_turns'], 2)

    def test_stop_repair_never_supervises_prefix(self):
        summary, derived = self.exercise(repair=True)
        self.assertTrue(summary['accepted'])
        self.assertEqual(summary['supervised_turns'], 1)
        self.assertEqual(derived[0]['supervision'], 'mask')
        self.assertEqual(len(derived[1]['context']['recent_turns']), 1)

    def test_unverified_stop_quarantines_episode(self):
        summary, _ = self.exercise(stop_verified=False)
        self.assertFalse(summary['accepted'])


if __name__ == '__main__':
    unittest.main()
