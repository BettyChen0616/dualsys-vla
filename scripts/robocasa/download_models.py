"""Download the fixed Harness-VLA RoboCasa model and support-only snapshot."""
import argparse
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=Path, required=True)
    args = parser.parse_args()
    host = json.loads(args.host.read_text())
    lock = json.loads((ROOT / 'configs/robocasa/dependencies.lock.json').read_text())
    os.environ.setdefault('HF_XET_CHUNK_CACHE_SIZE_BYTES', '0')
    model = lock['rldx_checkpoint']
    snapshot_download(model['repo_id'], revision=model['revision'], local_dir=host['rldx_checkpoint'], max_workers=3)
    support = lock['rldx_support']
    snapshot_download(support['repo_id'], revision=support['revision'], cache_dir=str(Path(host['hf_cache']) / 'hub'),
                      allow_patterns=['*.json', '*.txt', '*.jinja', '*.md', '*.png', '.gitattributes'],
                      ignore_patterns=['*.safetensors.index.json'], max_workers=3)
    Path(host['report']).mkdir(parents=True, exist_ok=True)
    (Path(host['report']) / 'model-download.json').write_text(json.dumps({'status':'complete','checkpoint':model,'support':support},indent=2)+'\n')

if __name__ == '__main__':
    main()
