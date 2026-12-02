"""Local visual reviewers with content-addressed, resumable request records."""

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from simplevla.eval.contract import ROOT, write_json
from simplevla.eval.serve import flashinfer_overlay, health, stop_owned


DATA_ROOT = Path('/mnt/disk1/cs25-chenjy/data')
VLLM = Path('/mnt/disk3/cs25-chenjy/miniconda3/envs/qwen35-vllm/bin/python')
TEACHER_MODEL = Path('/mnt/disk1/cs25-chenjy/models/Qwen3.8-27B')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write_rows(path, rows):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.tmp')
    with temporary.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)


def review_images(payload, images):
    context = payload.get('context') or payload.get('context_before') or {}
    current = context.get('current_observation', {}).get('observation_id')
    if current is None:
        return images
    import re
    labelled = []
    for picture in images:
        match = re.search(r'observation (\d+)', picture['label'])
        obs_id = int(match[1]) if match else current
        role = ('CURRENT decision observation' if obs_id == current else
                'AFTER recorded execution, audit only' if obs_id > current else 'PAST observation')
        labelled.append(({**picture, 'label': f'{role}: {picture["label"]}'}, obs_id))
    if 'context' in payload:  # current images first for causal review; preserve explicit IDs
        labelled.sort(key=lambda p: -p[1])
    return [p for p, _ in labelled]


class LocalTeacher:
    def __init__(self, root, port=18080):
        from openai import OpenAI
        self.root = Path(root)
        self.cache = self.root / 'teacher_requests'
        self.cache.mkdir(exist_ok=True)
        self.client = OpenAI(base_url=f'http://127.0.0.1:{port}/v1', api_key='local',
                             timeout=240, max_retries=0)
        self.model = 'qwen3.8-27b-clean'

    def ask(self, system, payload, images, *, attempt=0):
        images = review_images(payload, images)
        # Store paths/hashes instead of data URLs, so logs remain small and reviewable.
        record = {'model': self.model, 'thinking': False, 'system': system,
                  'payload': payload, 'images': [{**p, 'sha256': file_hash(p['path'])} for p in images],
                  'temperature': 0, 'max_tokens': 1700, 'format': 'json_object', 'attempt': attempt}
        key = digest(record)
        path = self.cache / (key + '.json')
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get('parsed') is not None:
                return saved['parsed'], key
        content = [{'type': 'text', 'text': json.dumps(payload, ensure_ascii=False)}]
        for picture in images:
            content.extend([
                {'type': 'text', 'text': picture['label']},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' +
                    base64.b64encode(Path(picture['path']).read_bytes()).decode()}},
            ])
        started = time.monotonic()
        errors = []
        for retry in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.model, temperature=0, max_tokens=1700,
                    response_format={'type': 'json_object'},
                    extra_body={'chat_template_kwargs': {'enable_thinking': False}},
                    messages=[{'role': 'system', 'content': system},
                              {'role': 'user', 'content': content}])
                choice = response.choices[0]
                raw = choice.message.content
                if choice.finish_reason != 'stop':
                    raise ValueError(f'teacher finish reason {choice.finish_reason}')
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError('teacher must return an object')
                write_json(path, {**record, 'parsed': parsed, 'raw': raw,
                                  'usage': response.usage.model_dump(), 'errors': errors,
                                  'elapsed_s': time.monotonic() - started})
                return parsed, key
            except Exception as exc:
                errors.append(f'{type(exc).__name__}: {exc}')
                time.sleep(min(2 ** retry, 4))
        write_json(path, {**record, 'parsed': None, 'errors': errors,
                          'elapsed_s': time.monotonic() - started})
        raise RuntimeError(f'teacher failed {key}: {errors[-1]}')


def start_teacher(root, port=18080):
    logs = Path(root) / 'teacher_service'
    logs.mkdir(exist_ok=True)
    if not (logs / 'python_overlay').exists():
        flashinfer_overlay(VLLM, logs)
    command = [str(VLLM), '-m', 'vllm.entrypoints.openai.api_server',
               '--model', str(TEACHER_MODEL), '--served-model-name', 'qwen3.8-27b-clean',
               '--host', '127.0.0.1', '--port', str(port), '--dtype', 'bfloat16',
               '--tensor-parallel-size', '4', '--gpu-memory-utilization', '0.85',
               '--max-model-len', '16384', '--max-num-seqs', '16',
               '--limit-mm-per-prompt', '{"image":6,"video":0}',
               '--default-chat-template-kwargs', '{"enable_thinking":false}',
               '--disable-custom-all-reduce']
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1,2,3',
           'VLLM_USE_FLASHINFER_SAMPLER': '0', 'VLLM_ALLREDUCE_USE_FLASHINFER': '0',
           'PYTHONPATH': f'{logs / "python_overlay"}:{ROOT}',
           'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'}
    with (logs / 'vllm.log').open('a') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    write_json(logs / 'launch.json', {'pid': process.pid, 'command': command})
    try:
        deadline = time.monotonic() + 660
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError('teacher exited; see teacher_service/vllm.log')
            try:
                models = health(f'http://127.0.0.1:{port}/v1/models', 2)
                if any(x['id'] == 'qwen3.8-27b-clean' for x in models['data']):
                    return process
            except (OSError, ValueError):
                pass
            time.sleep(2)
        raise RuntimeError('teacher readiness timeout')
    except BaseException:
        stop_owned(process)
        raise
